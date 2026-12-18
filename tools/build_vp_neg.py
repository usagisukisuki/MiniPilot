"""
build_vp_neg.py - visual / audio prompt の presence 学習用に、VP キャッシュの target 画像ごとの「写っていないカテゴリ」を作る

ネガの組 = (target 画像, その画像に写っていないカテゴリのプロンプト)。写っていないことは注釈で確かめる:
  coco       COCO 80 カテゴリのうち、その画像に注釈 (crowd・小さいものを含む) が 1 つもないもの (全カテゴリ注釈済み)
  lvis       その画像の neg_category_ids (人が不在を確認したカテゴリ)。注釈のあるカテゴリは除く
  mapillary  panoptic の thing カテゴリのうち、その画像にセグメントが 1 つもないもの (全ピクセル注釈済み)
カテゴリ ID は各キャッシュ (precompute_vp.py) と同じ。ref の有無は学習時に絞る。

出力: <cache>/<split>/neg.npz  image_id (U,) = target の画像 ID (重複なし、昇順), off (U+1,), cats (K,)

使い方:
  python tools/build_vp_neg.py --source coco --out /data2/kato/dataset/vp_cache_coco
  python tools/build_vp_neg.py --source lvis --out /data2/kato/dataset/vp_cache_lvis
  python tools/build_vp_neg.py --source mapillary --out /data2/kato/dataset/vp_cache_mapillary
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from precompute_vp import load_source  # noqa: E402


def build(args, split: str) -> None:
    out = os.path.join(args.out, split)
    t_img = np.unique(np.load(os.path.join(out, "targets.npz"))["image_id"])
    inst, _ = load_source(args, split)
    present = defaultdict(set)
    for a in inst["annotations"]:
        present[a["image_id"]].add(a["category_id"])
    all_cats = sorted(c["id"] for c in inst["categories"])
    imgs = {im["id"]: im for im in inst["images"]}

    off, cats = [0], []
    for iid in t_img.tolist():
        if args.source == "lvis":
            neg = set(imgs[iid].get("neg_category_ids", [])) - present[iid]
        else:
            neg = set(all_cats) - present[iid]
        cats.extend(sorted(neg))
        off.append(len(cats))
    off = np.array(off, dtype=np.int64)
    np.savez(os.path.join(out, "neg.npz"), image_id=t_img.astype(np.int64), off=off,
             cats=np.array(cats, dtype=np.int64))
    n = np.diff(off)
    print(f"[{args.source} {split}] images={len(t_img):,}  neg cats/image: mean {n.mean():.1f}  "
          f"min {n.min()}  no neg={int((n == 0).sum()):,}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="VP キャッシュのディレクトリ")
    p.add_argument("--source", choices=["coco", "lvis", "mapillary"], required=True)
    p.add_argument("--coco-root", default=D.COCO_ROOT)
    p.add_argument("--lvis-root", default="/data2/kato/dataset/lvis")
    p.add_argument("--mapillary-root", default=D.MAPILLARY_ROOT)
    args = p.parse_args()
    for sp in ("val", "train"):
        build(args, sp)


if __name__ == "__main__":
    main()
