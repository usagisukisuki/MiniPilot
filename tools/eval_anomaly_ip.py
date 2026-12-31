"""
eval_anomaly_ip.py - 画像プロンプト (image_prompt.OmniMatchPilot) を MVTec AD の「見本と同じ種類の欠陥だけ」で測る

見本・正解・指標は eval_anomaly_type.py と同じ (同じ seed なら見本も同じ)。画像のスコアはロジットの上位 5 マスの平均。
学習と設定選びには使わない。モデルの学習・選択が全部終わってから 1 回だけ測る。

使い方: bash tools/run_gpu0.sh tools/eval_anomaly_ip.py ./result/ckpts_ip_omni_distill_full --out ./result/anomaly_mvtec/ip_omni_distill_full [--cats bottle --shots 1]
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
import diag_anomaly  # noqa: E402
from diag_anomaly import RES, categories  # noqa: E402
from eval_anomaly import DEV  # noqa: E402
from eval_anomaly_match import bbox  # noqa: E402
from eval_anomaly_prompt import crop, top5  # noqa: E402
from eval_anomaly_type import KEYS, ap, auroc  # noqa: E402
from image_prompt import load_image_prompt  # noqa: E402


def load(path):
    return load_image_prompt(os.path.join(path, "best_model.pth"))


@torch.no_grad()
def run(m, x, prompts):
    """→ (見本の数, N, g²)。"""
    out = []
    for p in prompts:
        z = []
        for k in range(0, len(x), 64):
            q = x[k:k + 64]
            e = tuple(t.expand(len(q), *t.shape[1:]) for t in p)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z.append(m.heat(q, e).float())
        out.append(torch.cat(z))
    return torch.stack(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--shots", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--cats", nargs="*", default=None)
    p.add_argument("--out", default=os.path.join(RES, "ip"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ALL = list(diag_anomaly.CATS)
    if a.cats:
        diag_anomaly.CATS[:] = a.cats
    Ms, res = {os.path.basename(c.rstrip("/")).replace("ckpts_ip_", ""): load(c) for c in a.ckpts}, {}
    for c, ds, imgs, gt, _, _ in categories((224, 448)):
        t0, ci = time.time(), ALL.index(c)
        ty = np.array([x[1] for x in ds.items])
        types = [t for t in sorted(set(ty)) if t not in ("good", "combined")]
        g2, good = gt[:, ::2, ::2], torch.from_numpy(ty == "good").to(DEV)
        use, res[c], save = torch.from_numpy(ty != "combined").to(DEV), {}, {}
        X = {s: imgs[s].to(DEV) for s in (224, 448)}
        for ti, t in enumerate(types):
            isT = torch.from_numpy(ty == t).to(DEV)
            order = [int(i) for i in np.random.default_rng([a.seed, ci, ti]).permutation(np.flatnonzero(ty == t))]
            idx, Z = order[:a.shots + 2], {}
            refs = []
            for i in idx:
                im, b = Image.open(ds.items[i][0]).convert("RGB"), bbox(ds, i)
                refs.append([q[None].to(DEV).float() for q in crop(im, b, 224, 0.5)])
            for n, m in Ms.items():
                with torch.no_grad():
                    pr = [m.encode(*r) for r in refs]
                for s in (224, 448):
                    Z[f"{n} {s}"] = dict(zip(idx, run(m, X[s], pr)))
            for s, i in enumerate(order[:a.shots]):
                tri = [order[(s + d) % len(idx)] for d in range(3)]
                cfg = {k: (z[i], [i]) for k, z in Z.items()}
                cfg.update({k + " 見本 3 枚": (torch.stack([z[j] for j in tri]).mean(0), tri) for k, z in Z.items()})
                if s == 0:
                    save[f"{t}/ref"] = np.array(tri)
                    save.update({f"{t}/{k}": v[0].half().cpu().numpy() for k, v in cfg.items()})
                for k, (h, drop) in cfg.items():
                    sc, keep, g = top5(h), use.clone(), int(h.shape[1] ** 0.5)
                    keep[drop] = False
                    up = F.interpolate(h.view(-1, 1, g, g), size=g2.shape[1:], mode="bilinear", align_corners=False)[:, 0]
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
    for f, ks in (("ref", ("omni", "omni 見本 3 枚", "切り出し 112 (本番)", "切り出し 112 (本番) 見本 3 枚")), ("prompt", ("omni 448 差 見本 3 枚", "VP 448 差 見本 3 枚")),
                  ("type", ("新: ずれの向き (見本 1 枚)", "新: ずれの向き (見本 3 枚)"))):
        old = json.load(open(os.path.join(RES, f, "result.json")))["per_category"]
        for c in res:
            res[c].update({f"[比較] {k}": old[c][k] for k in ks})

    def cm(c, k, m):
        v = [np.mean([d[m] for d in x]) for x in res[c][k].values() if m in x[0]]
        return np.mean(v) if v else np.nan
    cats = list(res)
    print(f"{'':<34}" + "".join(f"{k:>8}" for k in KEYS))
    for k in sorted(res[cats[0]], key=lambda k: ("比較" in k, "見本 3 枚" in k)):
        print(f"{k:<34}" + "".join(f"{np.nanmean([cm(c, k, m) for c in cats]):8.1f}" for m in KEYS))
    rng, n = np.random.default_rng(0), list(Ms)
    for x, y in [(f"{p} 448", f"{q} 448") for p, q in zip(n, n[1:])] + [(f"{n[0]} 448", "[比較] omni"), (f"{n[0]} 448", "[比較] 切り出し 112 (本番)")]:
        for m in ("他欠陥", "正常", "全部"):
            d = np.array([cm(c, x, m) - cm(c, y, m) for c in cats])
            d = d[~np.isnan(d)]
            bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            print(f"{m}: {x} − {y}  {d.mean():+.1f} [{np.quantile(bs, .025):+.1f}, {np.quantile(bs, .975):+.1f}] 勝ち {(d > 0).sum()}/{len(d)}")


if __name__ == "__main__":
    main()
