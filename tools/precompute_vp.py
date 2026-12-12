"""
precompute_vp.py - visual prompt 学習用のキャッシュを COCO 2017 から作る

visual prompt タスク: 参照画像の bbox で囲った物体と同じカテゴリの物体を、別の画像から探してヒートマップにする。

  参照 (ref)    : COCO の 1 アノテーション (非 crowd、bbox 面積 >= 32^2、辺 >= 16)。
                  学習時に参照画像 + bbox を SAVPE (model.VisualPromptPilot) でエンコードする。
  対象 (target) : (画像, カテゴリ) の組。そのカテゴリの全インスタンス (crowd を含む) のマスクの和集合を
                  生徒のパッチグリッド (14×14) の被覆率にして保存する (教師ヒートマップの元)。
                  評価用に同じカテゴリの全 bbox (相対座標) も保存する。
                  そのカテゴリに 32^2 以上の非 crowd インスタンスが 1 つ以上ある組だけを使う。
  train は RefCOCO / RefCOCO+ / RefCOCOg の val/test 画像を除く (テキスト側の評価画像を学習に使わないため)。

出力 (<out>/<split>/, split = train | val):
  refs.npz      ann_id, image_id, cat_id, bbox (xyxy, 元画像のピクセル)
  targets.npz   image_id, cat_id, box_off (T+1,), boxes (K, 4) 相対 xyxy
  target_paths.json  target ごとの画像パス
  cov.dat       (T, grid*grid) float16  target ごとのマスク被覆率
<out>/categories.json, <out>/meta.json

使い方:
  python tools/precompute_vp.py --out /data2/kato/dataset/vp_cache_coco     (index → cov)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dataset as D  # noqa: E402

GRID = 14
MIN_AREA, MIN_SIDE = 32 * 32, 16
_JOBS: list = []


def _ann_path(coco_root, split):
    return os.path.join(coco_root, "annotations", f"instances_{split}2017.json")


def stage_index(args, split):
    """refs.npz / targets.npz / target_paths.json を作る。"""
    inst = json.load(open(_ann_path(args.coco_root, split)))
    imgs = {im["id"]: im for im in inst["images"]}
    excluded = D._refcoco_eval_image_ids(args.coco_root) if split == "train" else set()

    by_img_cat = defaultdict(list)
    for a in inst["annotations"]:
        if a["image_id"] in excluded:
            continue
        by_img_cat[(a["image_id"], a["category_id"])].append(a)

    def big(a):
        x, y, w, h = a["bbox"]
        return not a["iscrowd"] and w * h >= MIN_AREA and w >= MIN_SIDE and h >= MIN_SIDE

    refs = sorted((a for anns in by_img_cat.values() for a in anns if big(a)),
                  key=lambda a: (a["image_id"], a["id"]))
    tkeys = sorted(k for k, anns in by_img_cat.items() if any(big(a) for a in anns))

    out = os.path.join(args.out, split)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "refs.npz"),
             ann_id=np.array([a["id"] for a in refs], dtype=np.int64),
             image_id=np.array([a["image_id"] for a in refs], dtype=np.int64),
             cat_id=np.array([a["category_id"] for a in refs], dtype=np.int64),
             bbox=np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                            for a in refs], dtype=np.float32))
    box_off, boxes, paths = [0], [], []
    for iid, cid in tkeys:
        im = imgs[iid]
        W, H = im["width"], im["height"]
        for a in by_img_cat[(iid, cid)]:
            x, y, w, h = a["bbox"]
            boxes.append([max(0.0, x) / W, max(0.0, y) / H, min(W, x + w) / W, min(H, y + h) / H])
        box_off.append(len(boxes))
        paths.append(os.path.join(args.coco_root, f"{split}2017", im["file_name"]))
    np.savez(os.path.join(out, "targets.npz"),
             image_id=np.array([k[0] for k in tkeys], dtype=np.int64),
             cat_id=np.array([k[1] for k in tkeys], dtype=np.int64),
             box_off=np.array(box_off, dtype=np.int64), boxes=np.array(boxes, dtype=np.float32))
    json.dump(paths, open(os.path.join(out, "target_paths.json"), "w"))
    cats = {c["id"]: c["name"] for c in inst["categories"]}
    json.dump(cats, open(os.path.join(args.out, "categories.json"), "w"))
    print(f"[{split}] refs={len(refs):,}  targets={len(tkeys):,}  ref images={len({a['image_id'] for a in refs}):,}"
          f"  excluded images={len(excluded):,}", flush=True)


def _cov(i):
    import cv2
    from pycocotools import mask as mu
    segs, h, w = _JOBS[i]
    m = np.zeros((h, w), dtype=np.uint8)
    for seg in segs:
        if isinstance(seg, list):
            rle = mu.merge(mu.frPyObjects(seg, h, w))
        elif isinstance(seg.get("counts"), list):
            rle = mu.frPyObjects(seg, h, w)
        else:
            rle = seg
        m |= mu.decode(rle)
    cov = cv2.resize(m.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA)
    return np.clip(cov, 0, 1).reshape(-1).astype(np.float16)


def stage_cov(args, split):
    global _JOBS
    out = os.path.join(args.out, split)
    t = np.load(os.path.join(out, "targets.npz"))
    inst = json.load(open(_ann_path(args.coco_root, split)))
    imgs = {im["id"]: im for im in inst["images"]}
    segs = defaultdict(list)
    for a in inst["annotations"]:
        segs[(a["image_id"], a["category_id"])].append(a["segmentation"])
    _JOBS = [(segs[(int(i), int(c))], imgs[int(i)]["height"], imgs[int(i)]["width"])
             for i, c in zip(t["image_id"], t["cat_id"])]
    T = len(_JOBS)
    mm = np.memmap(os.path.join(out, "cov.dat"), dtype="float16", mode="w+", shape=(T, GRID * GRID))
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, c in enumerate(pool.imap(_cov, range(T), chunksize=64)):
            mm[i] = c
            if (i + 1) % 50000 == 0 or i + 1 == T:
                print(f"  [{split} cov] {i + 1:,}/{T:,}  {time.time() - t0:.0f}s", flush=True)
    mm.flush()
    cov = np.asarray(mm, dtype=np.float32)
    print(f"  [{split} cov] 空={int((cov.sum(1) == 0).sum())}  被覆パッチ数 平均 {(cov > 0).sum(1).mean():.1f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["index", "cov", "all"], default="all")
    p.add_argument("--split", choices=["train", "val", "both"], default="both")
    p.add_argument("--out", required=True)
    p.add_argument("--coco-root", default=D.COCO_ROOT)
    p.add_argument("--workers", type=int, default=16, help="cov の CPU プロセス数")
    args = p.parse_args()

    splits = ["val", "train"] if args.split == "both" else [args.split]
    stages = ["index", "cov"] if args.stage == "all" else [args.stage]
    for st in stages:
        for sp in splits:
            {"index": stage_index, "cov": stage_cov}[st](args, sp)

    meta = {"grid": GRID, "min_area": MIN_AREA, "min_side": MIN_SIDE}
    for sp in ("train", "val"):
        d = os.path.join(args.out, sp)
        if os.path.exists(os.path.join(d, "targets.npz")):
            meta[sp] = {"refs": int(len(np.load(os.path.join(d, "refs.npz"))["ann_id"])),
                        "targets": int(len(np.load(os.path.join(d, "targets.npz"))["image_id"])),
                        "cov": os.path.exists(os.path.join(d, "cov.dat"))}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print("meta:", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
