"""
eval_visa_ip.py - 画像プロンプトの各版と元の omni を VisA の「見本と同じ種類の欠陥だけ」で測る (評価専用。学習・設定選びには使わない)

指標・見本の選び方・画像のスコア (上位 5 マスの平均) は eval_anomaly_ip.py と同じ。VisA に合わせて結果を見る前に決めたこと:
  - 画像は公式の 1cls 分割の test だけ (欠陥 全部 + 正常の一部)
  - 種類は image_anno.csv の label。種類が 2 つ以上付いた画像は MVTec の combined と同じ扱いで、正解にも負例にも使わない
  - 見本 3 枚の平均に正解が 2 枚以上残るよう、5 枚以上ある種類だけを正解にする (少ない種類の画像も負例には使う)
  - マスクは 0 = 正常、1 以上 = 欠陥

使い方: bash tools/run_gpu0.sh tools/eval_visa_ip.py ./result/ckpts_ip_omni_distill_full [--cats candle --shots 1]
        python tools/eval_visa_ip.py --stats   (種類と枚数を表示するだけ)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from eval_anomaly import DEV, EIGHT, EVAL, MVTec, Pilot  # noqa: E402
from eval_anomaly_ip import load, run  # noqa: E402
from eval_anomaly_prompt import crop, top5  # noqa: E402
from eval_anomaly_type import KEYS, ap, auroc  # noqa: E402

ROOT = Path("/home/kato/minipilot_visa/data")
MIN = 5


def mask(path, size=None):
    m = Image.open(path)
    if size:
        m = m.resize((size, size), Image.NEAREST)
    m = np.asarray(m)
    return (m if m.ndim == 2 else m[..., :3].max(-1)) > 0


class VisA(MVTec):
    def __init__(self, cat, sizes=(224, 448)):
        self.cat, self.sizes = cat, sizes
        lab = {r["image"]: r["label"] for r in csv.DictReader(open(ROOT / cat / "image_anno.csv"))}
        self.items = []
        for r in csv.DictReader(open(ROOT / "split_csv" / "1cls.csv")):
            if r["object"] == cat and r["split"] == "test":
                ok = r["label"] == "normal"
                t = "good" if ok else lab[r["image"]].strip()
                self.items.append((ROOT / r["image"], "combined" if "," in t else t, None if ok else ROOT / r["mask"]))
        self.tf = {s: D._full_img_transform(s) for s in sizes}

    def __getitem__(self, i):
        p, _, gt = self.items[i]
        img = Image.open(p).convert("RGB")
        m = mask(gt, EVAL) if gt else np.zeros((EVAL, EVAL), bool)
        return {s: t(img) for s, t in self.tf.items()}, torch.from_numpy(m), torch.zeros(1)

    def types(self):
        n = Counter(x[1] for x in self.items)
        return [t for t in sorted(n) if t not in ("good", "combined") and n[t] >= MIN]


def bbox(ds, i):
    """一番大きい欠陥の枠 (相対 xyxy)。"""
    m = mask(ds.items[i][2])
    lab, _ = ndimage.label(m, EIGHT)
    ys, xs = ndimage.find_objects(lab)[int(np.bincount(lab.ravel())[1:].argmax())]
    return torch.tensor([xs.start / m.shape[1], ys.start / m.shape[0], xs.stop / m.shape[1], ys.stop / m.shape[0]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="*")
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--omni-ckpt", default="./result/ckpts_omni_img20_conv224/best_image.pth")
    p.add_argument("--shots", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--cats", nargs="*", default=None)
    p.add_argument("--out", default="./result/anomaly_visa/ip")
    p.add_argument("--stats", action="store_true")
    p.add_argument("--merge", nargs="*", default=None, help="カテゴリを分けて測った結果のフォルダをまとめて集計する")
    a = p.parse_args()
    if a.merge:
        rs = [json.load(open(os.path.join(d, "result.json"))) for d in a.merge]
        assert len({(tuple(r["args"]["ckpts"]), r["args"]["seed"], r["args"]["shots"]) for r in rs}) == 1
        assert sum(len(r["per_category"]) for r in rs) == len({c for r in rs for c in r["per_category"]})
        res = {c: v for r in rs for c, v in r["per_category"].items()}
        os.makedirs(a.out, exist_ok=True)
        json.dump({"args": rs[0]["args"], "per_category": res}, open(os.path.join(a.out, "result.json"), "w"), indent=1, ensure_ascii=False)
        return report(res, [os.path.basename(c.rstrip("/")).replace("ckpts_ip_", "") for c in rs[0]["args"]["ckpts"]])
    ALL = sorted({r["object"] for r in csv.DictReader(open(ROOT / "split_csv" / "1cls.csv"))})
    cats = a.cats or ALL
    dss = {c: VisA(c) for c in cats}
    if a.stats:
        for c, ds in dss.items():
            n = Counter(x[1] for x in ds.items)
            sz = [float(mask(x[2], EVAL).mean()) * 100 for x in ds.items if x[2]]
            print(f"{c}: 正常 {n.pop('good')}  混合 {n.pop('combined', 0)}  欠陥の面積の中央値 {np.median(sz):.2f}% 空のマスク {sum(s == 0 for s in sz)}"
                  f"  使う種類 {len(ds.types())}/{len(n)}  {dict(n)}")
        return
    os.makedirs(a.out, exist_ok=True)
    Ms = {os.path.basename(c.rstrip("/")).replace("ckpts_ip_", ""): load(c) for c in a.ckpts}
    P, res = Pilot(a.base_ckpt, a.omni_ckpt), {}
    with ThreadPoolExecutor(1) as ex:
        nxt = ex.submit(dss[cats[0]].load, 8)
        for n_c, c in enumerate(cats):
            t0, ci, ds = time.time(), ALL.index(c), dss[c]
            imgs, gt, _ = nxt.result()
            if n_c + 1 < len(cats):
                nxt = ex.submit(dss[cats[n_c + 1]].load, 8)
            ty, types = np.array([x[1] for x in ds.items]), ds.types()
            g2, good = gt.to(DEV)[:, ::2, ::2], torch.from_numpy(ty == "good").to(DEV)
            use, res[c], save = torch.from_numpy(ty != "combined").to(DEV), {}, {}
            X = {s: imgs[s].to(DEV) for s in (224, 448)}
            for ti, t in enumerate(types):
                isT = torch.from_numpy(ty == t).to(DEV)
                order = [int(i) for i in np.random.default_rng([a.seed, ci, ti]).permutation(np.flatnonzero(ty == t))]
                idx, Z, refs, old = order[:a.shots + 2], {}, [], []
                for i in idx:
                    im, b = Image.open(ds.items[i][0]).convert("RGB"), bbox(ds, i)
                    refs.append([q[None].to(DEV).float() for q in crop(im, b, 224, 0.5)])
                    old.append(crop(im, b, P.ref_size))
                for s in (224, 448):
                    z = P.image(imgs[s], torch.stack([q[0] for q in old]), torch.stack([q[1] for q in old]).float()).to(DEV).float()
                    Z[f"元の omni {s}"] = dict(zip(idx, z))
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
                        if (e & ~isT).any():
                            px = g2[e]
                            d.update({"他欠陥": auroc(sc[e], isT[e]), "画素他欠陥": auroc(up[e][px], tg[e][px])})
                        res[c].setdefault(k, {}).setdefault(t, []).append(d)
            np.savez(os.path.join(a.out, f"{c}.npz"), **save)
            print(f"{c} {time.time() - t0:.0f}s 種類 {len(types)}", flush=True)
            json.dump({"args": vars(a), "per_category": res}, open(os.path.join(a.out, "result.json"), "w"), indent=1, ensure_ascii=False)
    report(res, list(Ms))


def report(res, n):
    def cm(c, k, m):
        v = [np.mean([d[m] for d in x]) for x in res[c][k].values() if m in x[0]]
        return np.mean(v) if v else np.nan
    cats = [c for c in res if res[c]]
    print(f"カテゴリ {len(cats)}  種類 {sum(len(next(iter(res[c].values()))) for c in cats)}")
    print(f"{'':<34}" + "".join(f"{k:>8}" for k in KEYS))
    for k in sorted(res[cats[0]], key=lambda k: "見本 3 枚" in k):
        print(f"{k:<34}" + "".join(f"{np.nanmean([cm(c, k, m) for c in cats]):8.1f}" for m in KEYS))
    print("\nカテゴリごとの他欠陥 / 正常 (448、見本 1 枚)")
    names = ["元の omni", *n]
    for c in cats:
        print(f"{c:<12}" + "  ".join(f"{q} {cm(c, q + ' 448', '他欠陥'):.1f}/{cm(c, q + ' 448', '正常'):.1f}" for q in names))
    rng = np.random.default_rng(0)
    for suf in (" 448", " 448 見本 3 枚"):
        for x, y in [*zip(n, n[1:]), *((q, "元の omni") for q in n)]:
            for m in ("他欠陥", "正常", "全部"):
                d = np.array([cm(c, x + suf, m) - cm(c, y + suf, m) for c in cats])
                d = d[~np.isnan(d)]
                bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
                print(f"{m}: {x} − {y}{suf}  {d.mean():+.1f} [{np.quantile(bs, .025):+.1f}, {np.quantile(bs, .975):+.1f}] 勝ち {(d > 0).sum()}/{len(d)}")


if __name__ == "__main__":
    main()
