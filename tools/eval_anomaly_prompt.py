"""
eval_anomaly_prompt.py - 既存の MiniPilot に欠陥画像をプロンプトとして渡し、同じ種類の欠陥をどこまで見つけられるか (MVTec AD、学習なし)

正解・見本・指標は eval_anomaly_type.py と同じ (同じ seed なら見本も同じ)。重みはどれも変えない。
  ヒートマップ: 見本の切り出し → omni / VP → GCA → ヘッドのロジットをそのまま異常マップにする
    余白   : 切り出しで枠の各辺を広げる割合 (既定 0.1)
    差     : 見本の欠陥でのロジット − 同じ見本画像の枠の外 (正常) を切り出したときのロジットの平均
  照合       : omni の見本で GCA を通した特徴 (ヘッドの直前) を、見本画像の同じ特徴と比べる (DefectMatcher.score_type)。
    GCA なし の行は、同じ層の特徴を GCA を外して取り出した対照
画像のスコアはロジットの上位 5 マスの平均 (presence の行だけ log mean exp)。

使い方: bash tools/run_gpu0.sh tools/eval_anomaly_prompt.py [--cats toothbrush --shots 1]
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
from diag_anomaly import RES, categories, load_vp  # noqa: E402
from eval_anomaly import DEV, Pilot, presence_score  # noqa: E402
from eval_anomaly_match import DefectMatcher, bbox, dihedral  # noqa: E402
from eval_anomaly_type import KEYS, ap, auroc  # noqa: E402

top5 = lambda m: m.topk(5, -1).values.mean(-1)  # noqa: E731


def crop(im, b, size, pad=0.1):
    """枠 (相対 xyxy) の各辺を pad だけ広げて切り出す → (参照, 切り出し内の枠)。pad=0.1 は eval_anomaly_type.crop と同じ。"""
    W, H = im.size
    x1, y1, x2, y2 = (b * torch.tensor([W, H, W, H])).tolist()
    cw, ch = pad * (x2 - x1), pad * (y2 - y1)
    l, t, r, d = max(0., x1 - cw), max(0., y1 - ch), min(float(W), x2 + cw), min(float(H), y2 + ch)
    box = torch.tensor([(x1 - l) / (r - l), (y1 - t) / (d - t), (x2 - l) / (r - l), (y2 - t) / (d - t)])
    return D._full_img_transform(size)(im.resize((size, size), Image.BICUBIC, box=(l, t, r, d))), box


def normal_boxes(b, rng, n=4):
    """見本の枠と同じ大きさで、枠と重ならない位置を n 個。重ならない位置がなければ空 (差を取らない)。"""
    w, h = float(b[2] - b[0]), float(b[3] - b[1])
    c = [(x, y) for x in np.linspace(0, 1 - w, 9) for y in np.linspace(0, 1 - h, 9)
         if min(x + w, float(b[2])) - max(x, float(b[0])) <= 0 or min(y + h, float(b[3])) - max(y, float(b[1])) <= 0]
    return [torch.tensor([x, y, x + w, y + h], dtype=torch.float32) for x, y in (c[k] for k in rng.permutation(len(c))[:n])]


class Prompter:
    def __init__(self, base_ckpt, omni_ckpt):
        self.P, (self.vp, self.vs) = Pilot(base_ckpt, omni_ckpt), load_vp()
        self.M = DefectMatcher(base_ckpt)

    @torch.no_grad()
    def prepare(self, imgs):
        """最初の GCA より前はプロンプトによらず、omni と VP で共通 (凍結 DINOv3) なので、カテゴリごとに 1 回だけ計算する。"""
        self.low = {}
        for size in (224, 448):
            self.P.base.img_size = size
            self.low[size] = torch.cat([self.P.enc[size].coarse_lower(q.to(DEV)) for q in imgs[size].split(64)])

    def maps(self, size, kv, pad, gcas, head):
        """プロンプト (P, L, d) → ロジット (P, N, g²)。"""
        e, out = self.P.enc[size], []
        rope = e.rope(e.coarse_xy)
        keep, e.gcas = e.gcas, gcas or e.gcas
        for p in range(len(kv)):
            out.append(torch.cat([head(e.upper(q, rope, kv[p:p + 1].expand(len(q), -1, -1),
                                               None if pad is None else pad[p:p + 1].expand(len(q), -1))).squeeze(-1).float()
                                  for q in self.low[size].split(128)]))
        e.gcas = keep
        return torch.stack(out)

    @torch.no_grad()
    def omni(self, size, refs):
        o, b = self.P.omni, self.P.base
        h, mask = o.embed_image(torch.stack([r[0] for r in refs]).to(DEV), torch.stack([r[1] for r in refs]).to(DEV))
        return self.maps(size, b.connector(o.encode(h, mask, "image")), (mask == 0) if b.gca_mask else None, None, b.lin_seg_head)

    @torch.no_grad()
    def visual(self, size, refs):
        v = self.vp
        kv, pad = v.encode_prompt(torch.stack([r[0] for r in refs]).to(DEV), torch.stack([r[1] for r in refs]).to(DEV))
        return self.maps(size, kv, pad, dict(v.base.vision_model.gca_items(v.vp_gca)), v.vp_seg_head)

    @torch.no_grad()
    def steered(self, imgs, ref):
        """omni の見本で GCA を通した、ヘッド直前の特徴と、ブロック 5 の出力 (どちらも正規化)。"""
        o, b, e = self.P.omni, self.P.base, self.P.enc[448]
        h, mask = o.embed_image(ref[0][None].to(DEV), ref[1][None].to(DEV))
        kv, pad = b.connector(o.encode(h, mask, "image")), (mask == 0) if b.gca_mask else None
        b.img_size, f, lo = 448, [], []
        for q in imgs.split(32):
            low = e.coarse_lower(q.to(DEV))
            f.append(F.normalize(e.coarse_upper(low, kv.expand(len(q), -1, -1),
                                                None if pad is None else pad.expand(len(q), -1))[0].float(), dim=-1))
            lo.append(F.normalize(low[:, e.npt:].float(), dim=-1))
        return torch.cat(f), torch.cat(lo)

    def match(self, T, R, box):
        """T: テスト画像の特徴、R: 見本を回転・反転した 8 枚の特徴 → score_type。枠の扱いは DefectMatcher.prompt と同じ。"""
        g = 28
        e = torch.arange(g + 1) / g
        ov = [(torch.minimum(e[1:], box[k + 2]) - torch.maximum(e[:-1], box[k])).clamp(min=0) * g for k in (0, 1)]
        c = dihedral(ov[1][:, None] * ov[0][None]).flatten().to(DEV)
        inside, outside = c >= min(0.5, float(c.max())) - 1e-6, c == 0
        if outside.float().mean() < 0.025:
            outside = c <= c.quantile(0.2)
        R = R.flatten(0, 1)
        return self.M.score_type(T, (R[inside], R[outside]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--omni-ckpt", default="./result/ckpts_omni_img20_conv224/best_image.pth")
    p.add_argument("--shots", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--cats", nargs="*", default=None)
    p.add_argument("--out", default=os.path.join(RES, "prompt"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ALL = list(diag_anomaly.CATS)
    if a.cats:
        diag_anomaly.CATS[:] = a.cats
    Q, res = Prompter(a.base_ckpt, a.omni_ckpt), {}
    for c, ds, imgs, gt, _, _ in categories((224, 448)):
        t0, ci = time.time(), ALL.index(c)
        ty = np.array([x[1] for x in ds.items])
        types = [t for t in sorted(set(ty)) if t not in ("good", "combined")]
        g2, good = gt[:, ::2, ::2], torch.from_numpy(ty == "good").to(DEV)
        use, res[c], save = torch.from_numpy(ty != "combined").to(DEV), {}, {}
        Q.prepare(imgs)
        F0 = Q.M.features(imgs[448])                               # GCA なし: [ブロック 5, 最終層]
        d0 = F0.shape[-1] // 2
        last0 = F.normalize(F0[..., d0:], dim=-1)
        for ti, t in enumerate(types):
            isT = torch.from_numpy(ty == t).to(DEV)
            order = [int(i) for i in np.random.default_rng([a.seed, ci, ti]).permutation(np.flatnonzero(ty == t))]
            bx, Z = {i: bbox(ds, i) for i in order[:a.shots + 2]}, {}
            for i, b in bx.items():                                # 見本ごとのロジット (3 枚の平均にも使う)
                im = Image.open(ds.items[i][0]).convert("RGB")
                nb = normal_boxes(b, np.random.default_rng([a.seed, ci, ti, i]))
                so, sv = Q.P.ref_size, Q.vs
                ro = [crop(im, b, so)] + [crop(im, q, so) for q in nb]
                rv = [crop(im, b, sv)] + [crop(im, q, sv) for q in nb]
                wide = [crop(im, b, so, w) for w in (0.0, 0.5, 1.0)]
                diff = lambda z: z[0] - z[1:].mean(0) if len(z) > 1 else z[0]  # noqa: E731
                o2, o4 = Q.omni(224, ro + wide), Q.omni(448, ro)
                v2, v4 = Q.visual(224, rv), Q.visual(448, rv)
                n = len(ro)
                Z[i] = {"omni 224": o2[0], "omni 224 余白 0": o2[n], "omni 224 余白 0.5": o2[n + 1], "omni 224 余白 1.0": o2[n + 2],
                        "omni 448": o4[0], "VP 224": v2[0], "VP 448": v4[0], "omni 224 差": diff(o2[:n]),
                        "omni 448 差": diff(o4), "VP 224 差": diff(v2), "VP 448 差": diff(v4)}
            for s, i in enumerate(order[:a.shots]):
                tri = [order[(s + d) % len(bx)] for d in range(3)]
                cfg = {k: (z, top5(z), [i]) for k, z in Z[i].items()}
                for k in ("omni 224", "VP 224"):
                    cfg[k + " (presence)"] = (Z[i][k], presence_score(Z[i][k]), [i])
                for k in Z[i]:
                    if "余白" not in k:
                        z = torch.stack([Z[j][k] for j in tri]).mean(0)
                        cfg[k + " 見本 3 枚"] = (z, top5(z), tri)
                b, ref = bx[i], crop(Image.open(ds.items[i][0]).convert("RGB"), bx[i], Q.P.ref_size)
                rot = dihedral(imgs[448][i])
                (T1, L1), (R1, RL), R0 = Q.steered(imgs[448], ref), Q.steered(rot, ref), Q.M.features(rot)
                cat = lambda u, v: torch.cat([u, v], -1) / 2 ** 0.5  # noqa: E731
                for k, m in (("照合: 最終層、GCA あり", Q.match(T1, R1, b)),
                             ("照合: 最終層、GCA なし", Q.match(last0, F.normalize(R0[..., d0:], dim=-1), b)),
                             ("照合: ブロック 5 + 最終層、GCA あり", Q.match(cat(L1, T1), cat(RL, R1), b)),
                             ("照合: ブロック 5 + 最終層、GCA なし", Q.match(F0, R0, b))):
                    cfg[k] = (m, top5(m), [i])
                if s == 0:
                    save[f"{t}/ref"] = np.array(i)
                    save.update({f"{t}/{k}": v[0].half().cpu().numpy() for k, v in cfg.items()})
                for k, (m, sc, drop) in cfg.items():
                    keep = use.clone()
                    keep[drop] = False
                    h = int(m.shape[1] ** 0.5)
                    up = F.interpolate(m.view(-1, 1, h, h).float(), size=g2.shape[1:], mode="bilinear", align_corners=False)[:, 0]
                    tg, q, e = g2 & isT[:, None, None], keep & (isT | good), keep & ~good
                    d = {"正常": auroc(sc[q], isT[q]), "全部": auroc(sc[keep], isT[keep]), "全部AP": ap(sc[keep], isT[keep]),
                         "画素": auroc(up[keep].flatten(), tg[keep].flatten())}
                    if len(types) > 1:
                        px = g2[e]
                        d.update({"他欠陥": auroc(sc[e], isT[e]), "画素他欠陥": auroc(up[e][px], tg[e][px])})
                    res[c].setdefault(k, {}).setdefault(t, []).append(d)
        np.savez(os.path.join(a.out, f"{c}.npz"), **save)
        print(f"{c} {time.time() - t0:.0f}s", flush=True)
        json.dump({"args": vars(a), "per_category": res}, open(os.path.join(a.out, "result.json"), "w"), indent=1, ensure_ascii=False)

    cats = list(res)

    def cm(c, k, m):
        v = [np.mean([d[m] for d in x]) for x in res[c][k].values() if m in x[0]]
        return np.mean(v) if v else np.nan
    A, B = cats[::2], cats[1::2]
    print(f"{'':<34}" + "".join(f"{k:>8}" for k in KEYS) + "   他欠陥 前半/後半のカテゴリ")
    for k in res[cats[0]]:
        h = [np.nanmean([cm(c, k, "他欠陥") for c in x]) if x else np.nan for x in (A, B)]
        print(f"{k:<34}" + "".join(f"{np.nanmean([cm(c, k, m) for c in cats]):8.1f}" for m in KEYS) + f"   {h[0]:.1f} / {h[1]:.1f}")
    rng = np.random.default_rng(0)

    def comp(x, y, m):
        d = np.array([cm(c, x, m) - cm(c, y, m) for c in cats])
        d = d[~np.isnan(d)]
        if len(d):
            bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            print(f"{m}: {x} − {y}  {d.mean():+.1f} [{np.quantile(bs, .025):+.1f}, {np.quantile(bs, .975):+.1f}] 勝ち {(d > 0).sum()}/{len(d)}")
    for m in ("他欠陥", "全部"):
        for k in ("omni 224", "omni 448", "VP 224", "VP 448"):
            comp(k + " 差", k, m)
        for k in ("最終層", "ブロック 5 + 最終層"):
            comp(f"照合: {k}、GCA あり", f"照合: {k}、GCA なし", m)


if __name__ == "__main__":
    main()
