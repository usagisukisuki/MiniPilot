"""
precompute_mask.py - 学習データの物体マスクを生徒のパッチグリッド (14×14) の被覆率にして保存する

教師ヒートマップをマスクで絞る (--mask-cache) ためのキャッシュ。教師キャッシュ
(tools/precompute_teacher.py, index_mode="rows") と同じ行番号で引けるようにする。

  RefCOCO / RefCOCO+ / RefCOCOg : instances.json の segmentation (COCO ポリゴン)
  LVIS / Mapillary (DAM)        : annotations.json の mask_rle
  VG など                        : マスクなし (mask_idx = -1、学習時は教師をそのまま使う)

各パッチの値 = そのパッチのうちマスクが占める割合 (0〜1)。画像は縦横比を無視して正方形に
リサイズされるので、元画像のマスクを cv2.INTER_AREA で grid×grid に縮めれば同じになる。

出力:
  <out>/mask.dat      (M, grid*grid) float16  サンプルごとの被覆率
  <out>/mask_idx.npy  (N,) int32               教師キャッシュの行 → mask.dat の行 (-1 = マスクなし)
  <out>/meta.json     n_rows, n_masks, grid, sub_rows, dataset, seed

使い方:
  python tools/precompute_mask.py --dataset steervit --out /data2/kato/dataset/mask_cache_steervit
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
from pycocotools import mask as mask_utils

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dataset as D  # noqa: E402
from model import TINY_VIT_GRID, bbox_to_patch_dist  # noqa: E402

# fork した worker から参照する (コピーせずに共有)
_JOBS: list = []
_GRID = TINY_VIT_GRID


def _decode(job) -> np.ndarray:
    kind, seg, h, w = job
    if kind == "coco":
        if isinstance(seg, list):
            rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
        elif isinstance(seg.get("counts"), list):
            rle = mask_utils.frPyObjects(seg, h, w)
        else:
            rle = seg
    else:
        rle = dict(seg)
        if isinstance(rle["counts"], str):
            rle["counts"] = rle["counts"].encode("ascii")
    return mask_utils.decode(rle)


def _coverage(i: int) -> np.ndarray:
    m = _decode(_JOBS[i]).astype(np.float32)
    cov = cv2.resize(m, (_GRID, _GRID), interpolation=cv2.INTER_AREA)
    return np.clip(cov, 0.0, 1.0).reshape(-1).astype(np.float16)


def _jobs_refcoco(d: D.RefCOCOLocalDataset) -> list:
    inst = json.load(open(d.instances_path, encoding="utf-8"))
    size = {im["id"]: (im["height"], im["width"]) for im in inst["images"]}
    anns = {a["id"]: a for a in inst["annotations"]}
    jobs = []
    for s in d.samples:
        a = anns[s["ann_id"]]
        h, w = size[a["image_id"]]
        jobs.append(("coco", a["segmentation"], h, w))
    return jobs


def _jobs_dam(d: D.DAMDataset) -> list:
    data = json.load(open(d.ann_path, encoding="utf-8"))
    jobs = []
    for s in d.samples:
        img_id, k = s["src"]
        rle = data[img_id][k]["mask_rle"]
        jobs.append(("rle", rle, rle["size"][0], rle["size"][1]))
    return jobs


def main():
    global _JOBS
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="steervit")
    p.add_argument("--out", required=True)
    p.add_argument("--coco-root", default=D.COCO_ROOT)
    p.add_argument("--vg-root", default=D.VG_ROOT)
    p.add_argument("--gqa-root", default=D.GQA_ROOT)
    p.add_argument("--dam-root", default=D.DAM_ROOT)
    p.add_argument("--mapillary-root", default=D.MAPILLARY_ROOT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--teacher-cache", default=None, help="行数の一致を確認する教師キャッシュ")
    args = p.parse_args()

    train_loader, _ = D.build_loaders(
        dataset=args.dataset, batch_size=1, num_workers=0,
        coco_root=args.coco_root, vg_root=args.vg_root, gqa_root=args.gqa_root,
        dam_root=args.dam_root, mapillary_root=args.mapillary_root, seed=args.seed, max_val=1,
    )
    concat = train_loader.dataset
    index  = D.TeacherRowIndex(concat)
    gidx, _ = index.enumerate_rows()
    N = index.n_rows
    print(f"rows: {N:,}  (sub rows: {index.sub_rows})", flush=True)
    if args.teacher_cache:
        tmeta = json.load(open(os.path.join(args.teacher_cache, "meta.json")))
        if tmeta["n_samples"] != N or tmeta["sub_rows"] != index.sub_rows:
            raise ValueError(f"教師キャッシュと行が一致しない: {tmeta['n_samples']} / {tmeta['sub_rows']}")

    # サブデータセットごとのマスクの位置 (mask.dat 内の先頭)
    jobs, sub_off = [], []
    for d in index.subs:
        if isinstance(d, D.RefCOCOLocalDataset):
            sub_off.append(len(jobs))
            jobs += _jobs_refcoco(d)
        elif isinstance(d, D.DAMDataset):
            sub_off.append(len(jobs))
            jobs += _jobs_dam(d)
        else:
            sub_off.append(-1)
        print(f"  {type(d).__name__}: {len(d):,} サンプル  mask={'あり' if sub_off[-1] >= 0 else 'なし'}", flush=True)
    M = len(jobs)

    # 行 → mask.dat の行
    cum = np.array(index.cum, dtype=np.int64)
    si  = np.searchsorted(cum, gidx, side="right")
    li  = gidx - np.concatenate([[0], cum[:-1]])[si]
    off = np.array(sub_off, dtype=np.int64)[si]
    mask_idx = np.where(off >= 0, off + li, -1).astype(np.int32)

    os.makedirs(args.out, exist_ok=True)
    mm = np.memmap(os.path.join(args.out, "mask.dat"), dtype="float16", mode="w+", shape=(M, _GRID * _GRID))
    _JOBS = jobs
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, cov in enumerate(pool.imap(_coverage, range(M), chunksize=64)):
            mm[i] = cov
            if (i + 1) % 20000 == 0 or i + 1 == M:
                el = time.time() - t0
                print(f"  {i + 1:,}/{M:,}  {el:.0f}s  (残り {el / (i + 1) * (M - i - 1):.0f}s)", flush=True)
    mm.flush()
    np.save(os.path.join(args.out, "mask_idx.npy"), mask_idx)

    # 確認: マスクの重みのうち bbox と重なるパッチに入る割合 (≈1 のはず)、空マスクの数
    import torch
    for k, d in enumerate(index.subs):
        if sub_off[k] < 0:
            continue
        n = min(2000, len(d))
        cov = torch.from_numpy(np.asarray(mm[sub_off[k]:sub_off[k] + n], dtype=np.float32))
        boxes = []   # 画像を読まずに bbox を正規化する
        for s in d.samples[:n]:
            x, y, w, h = s["bbox"]
            if isinstance(d, D.RefCOCOLocalDataset):
                inst_h, inst_w = jobs[sub_off[k] + len(boxes)][2:]
            else:
                inst_h, inst_w = s["img_h"], s["img_w"]
            boxes.append([x / inst_w, y / inst_h, (x + w) / inst_w, (y + h) / inst_h])
        bb = bbox_to_patch_dist(torch.tensor(boxes, dtype=torch.float32), _GRID) > 0
        inside = (cov * bb).sum(1) / cov.sum(1).clamp(min=1e-8)
        empty = int((cov.sum(1) == 0).sum())
        print(f"  check {type(d).__name__}: bbox パッチ内の割合 平均 {inside.mean():.4f}  最小 {inside.min():.4f}"
              f"  空マスク {empty}/{n}  被覆パッチ数 平均 {(cov > 0).sum(1).float().mean():.1f}", flush=True)

    meta = {"n_rows": int(N), "n_masks": int(M), "grid": _GRID, "sub_rows": index.sub_rows,
            "dataset": args.dataset, "seed": args.seed}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"done: masks={M:,}  rows with mask={(mask_idx >= 0).sum():,}/{N:,}  -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
