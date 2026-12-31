"""
eval_anomaly_ref.py - 見本の入れ方 (切り出し / 正方形の切り出し / 画像全体) と、差に使う正常な部分の取り方を比べる (MVTec AD、学習なし)

どれも既存の重みで、見本画像 + 枠 → GCA → ヘッドのロジットをそのまま異常マップにする。テスト画像は 448px。
見本・正解・指標は eval_anomaly_type.py / eval_anomaly_prompt.py と同じ (同じ seed)。
  切り出し 112 (本番) : ckpts_vp_mix_crop112_presence (前回の VP)
  切り出し / 正方形 / 全体 224: ckpts_vp_{crop112,cropsq112,region}。学習条件は見本の入れ方以外同じ
  全体 448           : region の重みに、見本を学習時より大きい 448px で入れる
差 = 見本の欠陥でのロジット − 枠のすぐ近くの正常な部分 (4 か所まで) でのロジットの平均。
前回の「差」は枠と重ならない場所を無作為に選んでいて、背景に当たることが多かった (数字は prompt/result.json から読む)。

使い方: bash tools/run_gpu0.sh tools/eval_anomaly_ref.py [--cats bottle --shots 1]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
import diag_anomaly  # noqa: E402
from build_vp_crops import _FILL, _square_side  # noqa: E402
from diag_anomaly import RES, categories, load_vp  # noqa: E402
from eval_anomaly import DEV, Pilot  # noqa: E402
from eval_anomaly_match import bbox  # noqa: E402
from eval_anomaly_prompt import crop, normal_boxes, top5  # noqa: E402
from eval_anomaly_type import KEYS, ap, auroc  # noqa: E402
from model import box_to_patch_mask  # noqa: E402

VPS = {"切り出し 112 (本番)": ("vp_mix_crop112_presence", "crop", 112), "切り出し 112": ("vp_crop112", "crop", 112),
       "正方形 112": ("vp_cropsq112", "sq", 112), "全体 224": ("vp_region", "full", 224), "全体 448": ("vp_region", "full", 448)}


def near_boxes(b, n=4):
    """枠と同じ大きさで、枠から少し離れた (切り出しの余白が重ならない) 一番近い位置を n 個。互いに半分以上は重ねない。"""
    x1, y1, x2, y2 = b.tolist()
    w, h = x2 - x1, y2 - y1
    gx, gy = max(0.2 * w, 1 / 28), max(0.2 * h, 1 / 28)
    xs = [x for x in {x1, x1 - w - gx, x1 + w + gx, *np.linspace(0, 1 - w, 25)} if 0 <= x <= 1 - w + 1e-9]
    ys = [y for y in {y1, y1 - h - gy, y1 + h + gy, *np.linspace(0, 1 - h, 25)} if 0 <= y <= 1 - h + 1e-9]
    c = sorted((((x - x1) ** 2 + (y - y1) ** 2, x, y) for x in xs for y in ys
                if abs(x - x1) >= w + gx - 1e-6 or abs(y - y1) >= h + gy - 1e-6))
    out = []
    for _, x, y in c:
        if all(max(0, w - abs(x - u)) * max(0, h - abs(y - v)) < 0.5 * w * h for u, v in out):
            out.append((x, y))
        if len(out) == n:
            break
    return [torch.tensor([x, y, x + w, y + h], dtype=torch.float32) for x, y in out]


def crop_sq(im, b, S, context=0.1):
    """tools/build_vp_crops.py --square と同じ切り出し。"""
    W, H = im.size
    x1, y1, x2, y2 = (b * torch.tensor([W, H, W, H])).tolist()
    side = max(x2 - x1, y2 - y1) * (1 + 2 * context)
    sx, sy, r = _square_side(x1, x2, side, W), _square_side(y1, y2, side, H), S / side
    a, t, c, d = max(sx, 0.), max(sy, 0.), min(sx + side, float(W)), min(sy + side, float(H))
    p = [int(round(v * r)) for v in (a - sx, t - sy, c - sx, d - sy)]
    out = Image.new("RGB", (S, S), _FILL)
    out.paste(im.resize((max(1, p[2] - p[0]), max(1, p[3] - p[1])), Image.BICUBIC, box=(a, t, c, d)), (p[0], p[1]))
    return D._full_img_transform(S)(out), torch.tensor([(x1 - sx) / side, (y1 - sy) / side, (x2 - sx) / side, (y2 - sy) / side]).clamp(0, 1)


class Refs:
    def __init__(self, base_ckpt, omni_ckpt):
        self.P = Pilot(base_ckpt, omni_ckpt, sizes=(448,))
        w = {n: load_vp(f"./result/ckpts_{n}/best_model.pth")[0] for n in {v[0] for v in VPS.values()}}
        self.vps = {k: (w[n], mode, S) for k, (n, mode, S) in VPS.items()}
        t = self.P.base.vision_model.trunk.state_dict()             # 下のブロックを共用してよいか
        for v in w.values():
            assert all(torch.equal(t[k], q) for k, q in v.base.vision_model.trunk.state_dict().items())

    @torch.no_grad()
    def prepare(self, imgs):
        self.P.base.img_size = 448
        self.low = torch.cat([self.P.enc[448].coarse_lower(q.to(DEV)) for q in imgs.split(64)])

    @torch.no_grad()
    def maps(self, kv, pad, gcas, head):
        """プロンプト (P, L, d) → ロジット (P, N, 784)。順位だけを使うので bf16 で速くする。"""
        e, out = self.P.enc[448], []
        rope, keep = e.rope(e.coarse_xy), e.gcas
        e.gcas = gcas or keep
        for p in range(len(kv)):
            z = []
            for q in self.low.split(128):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    f = e.upper(q, rope, kv[p:p + 1].expand(len(q), -1, -1), None if pad is None else pad[p:p + 1].expand(len(q), -1))
                z.append(head(f.float()).squeeze(-1))
            out.append(torch.cat(z))
        e.gcas = keep
        return torch.stack(out)

    @torch.no_grad()
    def vp(self, name, im, boxes):
        """boxes[0] = 欠陥、残り = 正常な部分 → ロジット (P, N, 784)。"""
        v, mode, S = self.vps[name]
        if mode == "full":
            r = D._full_img_transform(S)(im)[None].to(DEV).expand(len(boxes), -1, -1, -1)
            kv, pad = v.encode_prompt(r, torch.stack(boxes).to(DEV))
            g2 = (S // 16) ** 2
            hit = box_to_patch_mask(boxes[0][None].to(DEV), S // 16).view(-1)
            pad = pad.clone()
            pad[1:, :g2] |= hit                                    # 欠陥のマスは正常な部分に入れない
            ok = ~pad[:, :g2].all(1)
            kv, pad = kv[ok], pad[ok]
        else:
            q = [(crop if mode == "crop" else crop_sq)(im, b, S) for b in boxes]
            kv, pad = v.encode_prompt(torch.stack([x[0] for x in q]).to(DEV), torch.stack([x[1] for x in q]).to(DEV))
        return self.maps(kv, pad, dict(v.base.vision_model.gca_items(v.vp_gca)), v.vp_seg_head)

    @torch.no_grad()
    def omni(self, im, boxes):
        o, b = self.P.omni, self.P.base
        q = [crop(im, x, self.P.ref_size) for x in boxes]
        h, mask = o.embed_image(torch.stack([x[0] for x in q]).to(DEV), torch.stack([x[1] for x in q]).to(DEV))
        return self.maps(b.connector(o.encode(h, mask, "image")), (mask == 0) if b.gca_mask else None, None, b.lin_seg_head)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--omni-ckpt", default="./result/ckpts_omni_img20_conv224/best_image.pth")
    p.add_argument("--shots", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--cats", nargs="*", default=None)
    p.add_argument("--out", default=os.path.join(RES, "ref"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ALL = list(diag_anomaly.CATS)
    if a.cats:
        diag_anomaly.CATS[:] = a.cats
    Q, res = Refs(a.base_ckpt, a.omni_ckpt), {}
    for c, ds, imgs, gt, _, _ in categories((448,)):
        t0, ci, n_none = time.time(), ALL.index(c), 0
        ty = np.array([x[1] for x in ds.items])
        types = [t for t in sorted(set(ty)) if t not in ("good", "combined")]
        g2, good = gt[:, ::2, ::2], torch.from_numpy(ty == "good").to(DEV)
        use, res[c], save = torch.from_numpy(ty != "combined").to(DEV), {}, {}
        Q.prepare(imgs[448])
        for ti, t in enumerate(types):
            isT = torch.from_numpy(ty == t).to(DEV)
            order = [int(i) for i in np.random.default_rng([a.seed, ci, ti]).permutation(np.flatnonzero(ty == t))]
            idx, Z = order[:a.shots + 2], {}
            for i in idx:
                im, b = Image.open(ds.items[i][0]).convert("RGB"), bbox(ds, i)
                nb = near_boxes(b) or normal_boxes(b, np.random.default_rng([a.seed, ci, ti, i]))
                n_none += not nb
                Z[i] = {}
                for k in (*VPS, "omni"):
                    z = Q.omni(im, [b, *nb]) if k == "omni" else Q.vp(k, im, [b, *nb])
                    Z[i][k], Z[i][k + " 差"] = z[0], z[0] - z[1:].mean(0) if len(z) > 1 else z[0]
            for s, i in enumerate(order[:a.shots]):
                tri = [order[(s + d) % len(idx)] for d in range(3)]
                cfg = {k: (z, [i]) for k, z in Z[i].items()}
                cfg.update({k + " 見本 3 枚": (torch.stack([Z[j][k] for j in tri]).mean(0), tri) for k in Z[i]})
                # presence を学習していない重みはロジットの高さが画像どうしで揃わないので、画像内で正規化した行も出す
                cfg.update({k + " 正規化": (cfg[k][0].log_softmax(-1), cfg[k][1]) for k in list(cfg) if "差" not in k})
                if s == 0:
                    save[f"{t}/ref"] = np.array(tri)
                    save.update({f"{t}/{k}": v[0].half().cpu().numpy() for k, v in cfg.items()})
                for k, (m, drop) in cfg.items():
                    sc, keep = top5(m), use.clone()
                    keep[drop] = False
                    up = F.interpolate(m.view(-1, 1, 28, 28).float(), size=g2.shape[1:], mode="bilinear", align_corners=False)[:, 0]
                    tg, q, e = g2 & isT[:, None, None], keep & (isT | good), keep & ~good
                    d = {"正常": auroc(sc[q], isT[q]), "全部": auroc(sc[keep], isT[keep]), "全部AP": ap(sc[keep], isT[keep]),
                         "画素": auroc(up[keep].flatten(), tg[keep].flatten())}
                    if len(types) > 1:
                        px = g2[e]
                        d.update({"他欠陥": auroc(sc[e], isT[e]), "画素他欠陥": auroc(up[e][px], tg[e][px])})
                    res[c].setdefault(k, {}).setdefault(t, []).append(d)
        np.savez(os.path.join(a.out, f"{c}.npz"), **save)
        print(f"{c} {time.time() - t0:.0f}s  正常な部分が取れない見本 {n_none}", flush=True)
        json.dump({"args": vars(a), "per_category": res}, open(os.path.join(a.out, "result.json"), "w"), indent=1, ensure_ascii=False)

    cats = list(res)
    old = json.load(open(os.path.join(RES, "prompt", "result.json")))["per_category"]
    for c in cats:                                                 # 前回の行 (無作為な正常部分)
        for k in ("VP 448", "VP 448 差", "VP 448 差 見本 3 枚", "omni 448", "omni 448 差", "omni 448 差 見本 3 枚"):
            res[c]["前回 " + k] = old[c][k]

    def cm(c, k, m):
        v = [np.mean([d[m] for d in x]) for x in res[c][k].values() if m in x[0]]
        return np.mean(v) if v else np.nan
    print(f"{'':<32}" + "".join(f"{k:>8}" for k in KEYS) + "   他欠陥 前半/後半のカテゴリ")
    for k in sorted(res[cats[0]], key=lambda k: ("見本 3 枚" in k, "差" in k)):
        h = [np.nanmean([cm(c, k, "他欠陥") for c in x]) if x else np.nan for x in (cats[::2], cats[1::2])]
        print(f"{k:<32}" + "".join(f"{np.nanmean([cm(c, k, m) for c in cats]):8.1f}" for m in KEYS) + f"   {h[0]:.1f} / {h[1]:.1f}")
    rng = np.random.default_rng(0)
    e3 = " 差 見本 3 枚"
    pairs = [("切り出し 112 (本番)" + e3, "前回 VP 448" + e3), ("omni" + e3, "前回 omni 448" + e3)]
    pairs += [(k + e, "切り出し 112" + e) for k in ("正方形 112", "全体 224", "全体 448") for e in ("", e3)]
    for m in ("他欠陥", "正常", "全部"):
        for x, y in pairs:
            d = np.array([cm(c, x, m) - cm(c, y, m) for c in cats])
            d = d[~np.isnan(d)]
            bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            print(f"{m}: {x} − {y}  {d.mean():+.1f} [{np.quantile(bs, .025):+.1f}, {np.quantile(bs, .975):+.1f}] 勝ち {(d > 0).sum()}/{len(d)}")


if __name__ == "__main__":
    main()
