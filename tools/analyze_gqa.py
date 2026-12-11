"""analyze_gqa.py - GQA val で SteerViT (と MiniPilot) の精度が低い理由を調べる

GQA の評価サンプルは scene graph のオブジェクトごとに作られ、text は "<最初の属性> <名前>" (属性がなければ名前だけ)。
referring expression ではないので、同じ画像に同じ名前・同じ text のオブジェクトが複数あると、
text だけではどれを指すか決まらない。これがどれだけ精度を下げているかを測る。

各サンプルについて:
  n_name / n_text : 同じ画像で同じ名前 / 同じ text のオブジェクト数 (面積フィルタ前の全オブジェクトで数える)
  area            : bbox の面積 / 画像の面積
  PA / AHP        : 通常の指標 (正解 bbox のみ)
  PA_any_text     : argmax が「同じ text のどれかのオブジェクト」の bbox 内なら正解とした PA
  PA_any_name     : 同じ名前のどれかのオブジェクトなら正解とした PA

使い方:
  bash tools/run_gpu0.sh tools/analyze_gqa.py \\
      --tiny h8=./result/ckpts_minipilot_steervit_distill_gcafix_deep6_h8/best_model.pth \\
      --n 10000 --out ./analysis/gqa
"""
import argparse
import collections
import json
import os
import random
import sys

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import GQA_ROOT, _full_img_transform, _load_rgb  # noqa: E402
from test import (DEVICE, STEERVIT_GRID, STEERVIT_IMG_SIZE, avg_heatmap_precision,  # noqa: E402
                  load_tiny, steervit_heatmap, tiny_heatmap)


def build_samples(gqa_root, split, min_area=32 * 32, min_side=16):
    """GQASceneGraphDataset と同じサンプル (同じ順序) に、曖昧さの情報を足して返す。"""
    with open(os.path.join(gqa_root, f"{split}_sceneGraphs.json"), encoding="utf-8") as f:
        sgs = json.load(f)
    samples = []
    for img_id, sg in sgs.items():
        W, H = sg["width"], sg["height"]
        objs = list(sg["objects"].values())

        def rel(o):
            return [max(0.0, o["x"]) / W, max(0.0, o["y"]) / H,
                    min(float(W), o["x"] + o["w"]) / W, min(float(H), o["y"] + o["h"]) / H]

        def text_of(o):
            a = o.get("attributes", [])
            return f"{a[0]} {o['name']}" if a else o["name"]
        by_name, by_text = collections.defaultdict(list), collections.defaultdict(list)
        for o in objs:
            by_name[o["name"]].append(rel(o))
            by_text[text_of(o)].append(rel(o))
        for o in objs:
            if o["w"] * o["h"] < min_area or o["w"] < min_side or o["h"] < min_side:
                continue
            t = text_of(o)
            samples.append({
                "img_path": os.path.join(gqa_root, "images", f"{img_id}.jpg"),
                "bbox": rel(o), "text": t, "name": o["name"], "has_attr": bool(o.get("attributes")),
                "n_name": len(by_name[o["name"]]), "n_text": len(by_text[t]),
                "boxes_name": by_name[o["name"]], "boxes_text": by_text[t],
                "area": o["w"] * o["h"] / (W * H), "n_objs": len(objs),
            })
    return samples


class DS(Dataset):
    def __init__(self, samples, sizes):
        self.s, self.tf = samples, {k: _full_img_transform(k) for k in sizes}

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        img, _ = _load_rgb(self.s[i]["img_path"])
        return {k: tf(img) for k, tf in self.tf.items()}, torch.tensor(self.s[i]["bbox"]), self.s[i]["text"], i


def collate(b):
    imgs, bb, t, idx = zip(*b)
    return {k: torch.stack([x[k] for x in imgs]) for k in imgs[0]}, torch.stack(bb), list(t), list(idx)


def center_in(cx, cy, boxes):
    return any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in boxes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiny", action="append", default=[], help="name=ckpt")
    p.add_argument("--steervit-ckpt", default="./pretrained_weights/steervit_dinov2_base (1).pth")
    p.add_argument("--split", default="val")
    p.add_argument("--n", type=int, default=10000, help="ランダムに選ぶサンプル数 (seed 0)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--out", default="./analysis/gqa")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    samples = build_samples(GQA_ROOT, args.split)
    n_all = len(samples)
    samples = random.Random(0).sample(samples, min(args.n, n_all))
    print(f"[GQA {args.split}] {n_all:,} サンプル中 {len(samples):,} を使用", flush=True)

    from steervit.model import SteerViT
    models = {"SteerViT": (SteerViT.from_pretrained(args.steervit_ckpt, device=DEVICE).eval(), STEERVIT_IMG_SIZE)}
    for t in args.tiny:
        name, ck = t.split("=", 1)
        m = load_tiny(ck)
        models[name] = (m, m.img_size)
    dl = DataLoader(DS(samples, {s for _, s in models.values()}), batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, pin_memory=True, collate_fn=collate)

    res = {n: [None] * len(samples) for n in models}
    with torch.no_grad():
        for imgs, bb, texts, idx in dl:
            bb = bb.to(DEVICE)
            for name, (m, size) in models.items():
                x = imgs[size].to(DEVICE, non_blocking=True)
                if name == "SteerViT":
                    h, g = steervit_heatmap(m, x, texts), STEERVIT_GRID
                else:
                    h, g = tiny_heatmap(m, x, texts), m.grid_size
                ahp = avg_heatmap_precision(h, bb, g).float().cpu().tolist()
                am = h.argmax(-1).cpu().tolist()
                for j, i in enumerate(idx):
                    cx, cy = (am[j] % g + 0.5) / g, (am[j] // g + 0.5) / g
                    s = samples[i]
                    res[name][i] = {"pa": float(center_in(cx, cy, [s["bbox"]])), "ahp": ahp[j],
                                    "pa_any_text": float(center_in(cx, cy, s["boxes_text"])),
                                    "pa_any_name": float(center_in(cx, cy, s["boxes_name"])),
                                    "cx": cx, "cy": cy}
            if idx[0] % (args.batch_size * 20) == 0:
                print(f"  {idx[0]}/{len(samples)}", flush=True)

    # ── 集計 ──
    def agg(rows):
        n = len(rows)
        return {"n": n, **{k: 100 * sum(r[k] for r in rows) / n for k in ("pa", "ahp", "pa_any_text", "pa_any_name")}}

    def bucket(v, edges, labels):
        for e, l in zip(edges, labels):
            if v <= e:
                return l
        return labels[-1]

    groups = {
        "all": lambda s: "all",
        "n_text": lambda s: bucket(s["n_text"], [1, 2, 5], ["1", "2", "3-5", "6+"]),
        "n_name": lambda s: bucket(s["n_name"], [1, 2, 5], ["1", "2", "3-5", "6+"]),
        "area": lambda s: bucket(s["area"], [0.01, 0.05, 0.2], ["<1%", "1-5%", "5-20%", ">20%"]),
        "has_attr": lambda s: "attr" if s["has_attr"] else "name only",
    }
    summary = {"n_all": n_all, "n_used": len(samples), "groups": {}}
    for gname, f in groups.items():
        summary["groups"][gname] = {}
        keys = sorted({f(s) for s in samples}, key=str)
        for k in keys:
            ids = [i for i, s in enumerate(samples) if f(s) == k]
            summary["groups"][gname][k] = {"frac": 100 * len(ids) / len(samples),
                                           **{n: agg([res[n][i] for i in ids]) for n in models}}
    # 名前ごと (多い順に 30 個)
    cnt = collections.Counter(s["name"] for s in samples)
    summary["names"] = {}
    for nm, c in cnt.most_common(30):
        ids = [i for i, s in enumerate(samples) if s["name"] == nm]
        summary["names"][nm] = {"n": c, "n_name_mean": sum(samples[i]["n_name"] for i in ids) / c,
                                "area_mean": 100 * sum(samples[i]["area"] for i in ids) / c,
                                **{n: agg([res[n][i] for i in ids]) for n in models}}

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(args.out, "per_sample.json"), "w") as f:
        json.dump([{k: v for k, v in s.items() if not k.startswith("boxes")} | {n: res[n][i] for n in models}
                   for i, s in enumerate(samples)], f)

    names = list(models)
    for gname, rows in summary["groups"].items():
        print(f"\n== {gname}")
        print(f"{'group':<10} {'frac%':>6} " + " | ".join(f"{n + ' PA':>12} {'AHP':>5} {'any_text':>8} {'any_name':>8}"
                                                         for n in names))
        for k, r in rows.items():
            print(f"{k:<10} {r['frac']:6.1f} " + " | ".join(
                f"{r[n]['pa']:12.1f} {r[n]['ahp']:5.1f} {r[n]['pa_any_text']:8.1f} {r[n]['pa_any_name']:8.1f}"
                for n in names))
    print("\n== names (多い順)")
    print(f"{'name':<12} {'n':>5} {'n_name':>6} {'area%':>6} " + " | ".join(f"{n + ' PA':>12} {'any_name':>8}" for n in names))
    for nm, r in summary["names"].items():
        print(f"{nm:<12} {r['n']:5d} {r['n_name_mean']:6.1f} {r['area_mean']:6.1f} " + " | ".join(
            f"{r[n]['pa']:12.1f} {r[n]['pa_any_name']:8.1f}" for n in names))


if __name__ == "__main__":
    main()
