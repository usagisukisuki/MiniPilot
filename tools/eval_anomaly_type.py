"""
eval_anomaly_type.py - 見本 (欠陥画像 + 枠) と同じ種類の欠陥だけを見つけられるか (MVTec AD、学習なし)

正解は見本と同じ種類の欠陥だけ。正常画像と、違う種類の欠陥はどちらも負例。複数の欠陥が混ざる combined は除く。見本の画像は評価から外す。
  画像: 正常 = 正常画像との AUROC / 他欠陥 = 違う種類の欠陥画像との AUROC / 全部 = 両方をまとめた AUROC と AP
  画素: 全画素の AUROC / 欠陥の画素だけで同じ種類か違う種類か (画素他欠陥)
種類 → カテゴリ → 全体の順に平均する。欠陥が 1 種類のカテゴリ (toothbrush) は「他欠陥」の平均に入れない。

使い方: bash tools/run_gpu0.sh tools/eval_anomaly_type.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from diag_anomaly import CATS, RES, categories, load_vp  # noqa: E402
from eval_anomaly import DEV, Pilot, presence_score  # noqa: E402
from eval_anomaly_match import DefectMatcher, bbox  # noqa: E402

KEYS = ("正常", "他欠陥", "全部", "全部AP", "画素", "画素他欠陥")
NEW, NEW3, OLD = "新: ずれの向き (見本 1 枚)", "新: ずれの向き (見本 3 枚)", "前: 違い + 近さ"


def auroc(s, y) -> float:
    s, o = s.float().sort()
    _, inv, n = torch.unique_consecutive(s, return_inverse=True, return_counts=True)
    r, y = (n.cumsum(0) - (n - 1) / 2)[inv].double(), y[o]
    P = y.sum().double()
    return float(((r * y).sum() - P * (P + 1) / 2) / (P * (len(y) - P))) * 100


def ap(s, y) -> float:
    y = y[s.argsort(descending=True)].double()
    return float((y.cumsum(0) / torch.arange(1, len(y) + 1, device=y.device) * y).sum() / y.sum()) * 100


def crop(ds, i, b, size):
    """tools/build_vp_crops.py と同じ切り出し (各辺 10% 広げる) → (参照, 切り出し内の bbox)。"""
    im = Image.open(ds.items[i][0]).convert("RGB")
    W, H = im.size
    x1, y1, x2, y2 = (b * torch.tensor([W, H, W, H])).tolist()
    cw, ch = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
    l, t, r, d = max(0., x1 - cw), max(0., y1 - ch), min(float(W), x2 + cw), min(float(H), y2 + ch)
    box = torch.tensor([(x1 - l) / (r - l), (y1 - t) / (d - t), (x2 - l) / (r - l), (y2 - t) / (d - t)])
    return D._full_img_transform(size)(im.resize((size, size), Image.BICUBIC, box=(l, t, r, d))), box


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--omni-ckpt", default="./result/ckpts_omni_img20_conv224/best_image.pth")
    p.add_argument("--shots", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default=os.path.join(RES, "type"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    M, P, (vp, vs) = DefectMatcher(a.base_ckpt), Pilot(a.base_ckpt, a.omni_ckpt), load_vp()
    res, chance = {}, {}
    for ci, (c, ds, imgs, gt, lab, _) in enumerate(categories((224, 448))):
        T, ty = M.features(imgs[448]), np.array([x[1] for x in ds.items])
        types = [t for t in sorted(set(ty)) if t not in ("good", "combined")]
        g2, small = gt[:, ::2, ::2], imgs[224].to(DEV)
        use, good = (torch.from_numpy(ty == t).to(DEV) for t in ("combined", "good"))
        use, res[c], chance[c], save = ~use, {}, {}, {}
        for ti, t in enumerate(types):
            isT = torch.from_numpy(ty == t).to(DEV)
            rng = np.random.default_rng([a.seed, ci, ti])
            order = [int(i) for i in rng.permutation(np.flatnonzero(ty == t))]
            chance[c][t] = float((isT & use).sum() / use.sum()) * 100
            refs = order[:a.shots]
            bx = {i: bbox(ds, i) for i in order[:a.shots + 2]}
            pr = {i: M.prompt(imgs[448][i], b) for i, b in bx.items()}
            cr = [crop(ds, i, bx[i], P.ref_size) for i in refs]
            zo = P.image(imgs[224], torch.stack([q[0] for q in cr]), torch.stack([q[1] for q in cr])).to(DEV)
            for s, i in enumerate(refs):
                tri = [order[(s + d) % len(bx)] for d in range(3)]
                one, three = M.score_type(T, pr[i]), M.score_type(T, tuple(torch.cat([pr[j][q] for j in tri]) for q in (0, 1)))
                old = M.score(T, pr[i])[0]
                r, b = crop(ds, i, bx[i], vs)
                with torch.no_grad():
                    zv = torch.cat([vp(q, r[None].to(DEV).expand(len(q), -1, -1, -1), b[None].to(DEV).expand(len(q), -1)).float()
                                    for q in small.split(128)])
                top5 = lambda m: m.topk(5, -1).values.mean(-1)
                cfg = {NEW: (one, top5(one), [i]), NEW3: (three, top5(three), tri), OLD: (old, old.amax(-1), [i]),
                       "omni": (zo[s].softmax(-1), presence_score(zo[s]), [i]), "VP": (zv.softmax(-1), presence_score(zv), [i])}
                if s == 0:
                    save[t] = one.half().cpu().numpy()
                    save[f"{t}/ref"] = np.array(i)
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
    json.dump({"args": vars(a), "chance_ap": chance, "per_category": res}, open(os.path.join(a.out, "result.json"), "w"),
              indent=1, ensure_ascii=False)

    def cat_mean(c, k, m):
        v = [np.mean([d[m] for d in ds_]) for ds_ in res[c][k].values() if m in ds_[0]]
        return np.mean(v) if v else np.nan
    print(f"{'':<28}" + "".join(f"{k:>9}" for k in KEYS))
    for k in res[CATS[0]]:
        print(f"{k:<28}" + "".join(f"{np.nanmean([cat_mean(c, k, m) for c in CATS]):9.1f}" for m in KEYS))
    print(f"AP の偶然の水準 {np.mean([np.mean(list(v.values())) for v in chance.values()]):.1f}")
    rng = np.random.default_rng(0)
    for m in ("他欠陥", "全部", "正常"):
        for o in (OLD, "omni", "VP"):
            d = np.array([cat_mean(c, NEW, m) - cat_mean(c, o, m) for c in CATS])
            d = d[~np.isnan(d)]
            bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            print(f"{m}: 新 − {o}  {d.mean():+.1f} [{np.quantile(bs, .025):+.1f}, {np.quantile(bs, .975):+.1f}] 勝ち {(d > 0).sum()}/{len(d)}")
    print("\n種類ごとの他欠陥 / 正常 (新、見本 1 枚)")
    for c in CATS:
        print(f"  {c:<11}" + "  ".join(f"{t} {np.mean([d.get('他欠陥', np.nan) for d in v]):.0f}/{np.mean([d['正常'] for d in v]):.0f}"
                                       for t, v in res[c][NEW].items()))


if __name__ == "__main__":
    main()
