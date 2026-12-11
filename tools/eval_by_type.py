"""eval_by_type.py - 表現の種類ごとに SteerViT と MiniPilot の PA / AHP を比べる

RefCOCO / RefCOCO+ / RefCOCOg の各 split で、referring expression を次の種類に分けて
PA / AHP を集計し、SteerViT との差がどの種類の表現で出ているかを見る。

  spatial : 位置語 (left, right, top, behind, …) を含む
  color   : 色の語を含む
  clothing: 服・身につけるものの語を含む
  short   : 2 語以下
  long    : 6 語以上
  (all)   : 全サンプル

1 サンプルに 1 つの表現を固定し (fix_text=True)、SteerViT と MiniPilot に同じ表現を入れる。
test.py は表現をランダムに選ぶので、全体の数値は README の表と少しずれる。

使い方:
  bash tools/run_gpu0.sh tools/eval_by_type.py \\
      --tiny h8=./result/ckpts_minipilot_steervit_distill_gcafix_deep6_h8/best_model.pth \\
      --out ./analysis/by_type
"""
import argparse
import json
import os
import re
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import RefCOCOLocalDataset  # noqa: E402
from test import (DEVICE, STEERVIT_GRID, STEERVIT_IMG_SIZE, avg_heatmap_precision,  # noqa: E402
                  load_tiny, pointing_accuracy, steervit_heatmap, tiny_heatmap)

COCO_ROOT = "/data2/kato/dataset/coco"
SPATIAL = {"left", "right", "top", "bottom", "middle", "center", "centre", "front", "back", "behind",
           "upper", "lower", "near", "far", "closest", "closer", "nearest", "farthest", "furthest",
           "above", "below", "under", "next", "side", "corner", "edge", "first", "second", "third",
           "last", "leftmost", "rightmost", "topmost", "bottommost", "background", "foreground",
           "lft", "rt", "rite", "bot", "btm", "mid"}
COLOR = {"red", "blue", "green", "yellow", "white", "black", "brown", "gray", "grey", "orange", "pink",
         "purple", "tan", "beige", "dark", "light", "silver", "gold", "golden", "blond", "blonde"}
CLOTHING = {"shirt", "tshirt", "jacket", "coat", "hat", "cap", "pants", "jeans", "shorts", "dress", "skirt",
            "sweater", "hoodie", "vest", "suit", "tie", "uniform", "helmet", "glasses", "sunglasses",
            "shoes", "boots", "scarf", "jersey", "top", "striped", "stripes", "plaid", "hair", "wearing"}
SPLITS = [("refcoco", "val"), ("refcoco", "testA"), ("refcoco", "testB"),
          ("refcoco+", "val"), ("refcoco+", "testA"), ("refcoco+", "testB"), ("refcocog", "val")]


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def categories(text: str) -> list[str]:
    w = words(text)
    ws = set(w)
    cats = ["all"]
    cats.append("spatial" if ws & SPATIAL else "no_spatial")
    if ws & COLOR:
        cats.append("color")
    if ws & (CLOTHING - {"top"}):
        cats.append("clothing")
    if len(w) <= 2:
        cats.append("short")
    elif len(w) >= 6:
        cats.append("long")
    return cats


def loader(dataset, split, img_size, bs, nw):
    ds = RefCOCOLocalDataset(refcoco_dir=os.path.join(COCO_ROOT, dataset), coco_root=COCO_ROOT, split=split,
                             full_img_size=img_size, max_samples=None, seed=0, fix_text=True)

    def collate(batch):
        imgs, bboxes, texts = zip(*batch)
        return torch.stack(imgs), torch.stack(bboxes), list(texts)
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True, collate_fn=collate)


@torch.no_grad()
def run(heat_fn, grid, dl):
    out = []
    for imgs, bb, texts in dl:
        imgs, bb = imgs.to(DEVICE, non_blocking=True), bb.to(DEVICE, non_blocking=True)
        h = heat_fn(imgs, texts)
        pa = pointing_accuracy(h, bb, grid).float().cpu().tolist()
        ahp = avg_heatmap_precision(h, bb, grid).float().cpu().tolist()
        out += [{"text": t, "pa": p, "ahp": a} for t, p, a in zip(texts, pa, ahp)]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiny", action="append", required=True, help="name=ckpt (複数可)")
    p.add_argument("--steervit-ckpt", default="./pretrained_weights/steervit_dinov2_base (1).pth")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--out", default="./analysis/by_type")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from steervit.model import SteerViT
    models = {"SteerViT": (SteerViT.from_pretrained(args.steervit_ckpt, device=DEVICE).eval(), None)}
    for t in args.tiny:
        name, ck = t.split("=", 1)
        models[name] = (load_tiny(ck), ck)

    per_sample = {}
    for ds, sp in SPLITS:
        key = f"{ds}/{sp}"
        per_sample[key] = {}
        for name, (m, _) in models.items():
            if name == "SteerViT":
                res = run(lambda x, t: steervit_heatmap(m, x, t), STEERVIT_GRID,
                          loader(ds, sp, STEERVIT_IMG_SIZE, args.batch_size, args.num_workers))
            else:
                res = run(lambda x, t: tiny_heatmap(m, x, t), m.grid_size,
                          loader(ds, sp, m.img_size, args.batch_size, args.num_workers))
            per_sample[key][name] = res
        texts = [r["text"] for r in per_sample[key]["SteerViT"]]
        for name in models:
            assert [r["text"] for r in per_sample[key][name]] == texts, f"text mismatch: {key} {name}"
        print(f"  {key} done ({len(texts)} samples)", flush=True)

    # 集計
    names = list(models)
    cats_order = ["all", "spatial", "no_spatial", "color", "clothing", "short", "long"]
    summary = {}
    groups = {k: [k] for k in per_sample}
    groups["RefCOCO (all splits)"] = [k for k in per_sample if k.startswith("refcoco/")]
    groups["RefCOCO+ (all splits)"] = [k for k in per_sample if k.startswith("refcoco+/")]
    for g, keys in groups.items():
        summary[g] = {}
        for c in cats_order:
            row = {}
            for name in names:
                rs = [r for k in keys for r in per_sample[k][name] if c in categories(r["text"])]
                if rs:
                    row[name] = {"n": len(rs), "PA": 100 * sum(r["pa"] for r in rs) / len(rs),
                                 "AHP": 100 * sum(r["ahp"] for r in rs) / len(rs)}
            if row:
                summary[g][c] = row

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"models": {n: ck for n, (_, ck) in models.items()}, "summary": summary}, f, indent=1)
    with open(os.path.join(args.out, "per_sample.json"), "w") as f:
        json.dump(per_sample, f)

    other = [n for n in names if n != "SteerViT"]
    for g, rows in summary.items():
        print(f"\n== {g}")
        hdr = f"{'type':<11} {'n':>6} {'SV PA':>6} {'SV AHP':>6}"
        for n in other:
            hdr += f" | {n + ' PA':>9} {'ΔPA':>6} {n + ' AHP':>10} {'ΔAHP':>6}"
        print(hdr)
        for c, row in rows.items():
            sv = row["SteerViT"]
            line = f"{c:<11} {sv['n']:>6} {sv['PA']:6.1f} {sv['AHP']:6.1f}"
            for n in other:
                r = row[n]
                line += f" | {r['PA']:9.1f} {r['PA'] - sv['PA']:+6.1f} {r['AHP']:10.1f} {r['AHP'] - sv['AHP']:+6.1f}"
            print(line)


if __name__ == "__main__":
    main()
