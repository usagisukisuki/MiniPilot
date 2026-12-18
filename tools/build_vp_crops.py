"""
build_vp_crops.py - visual prompt の参照 bbox を元画像から切り出してキャッシュする

参照 (refs.npz の各行) の bbox を各辺 --context (既定 10%) ずつ広げ、画像内に収めて切り出し、
--size × --size に縮小 (縦横比は無視、dataset.py の Resize と同じ) して JPEG で保存する。
--square では縦横比を保つ: 一辺 = bbox の長辺 × (1 + 2·context) の正方形を bbox 中心に置き、
画像からはみ出す軸は画像内へずらし、それでも収まらない分 (一辺 > 画像の幅/高さ) は平均色で埋める。
出力は crops_sq/ と crop_box_sq.npy。
元解像度から切り出すので、224px の全体画像では数パッチにしかならない小さい物体も細かく見える。

出力 (<vp-cache>/<split>/):
  crops/<k // 1000>/<k>.jpg   参照 k の切り出し
  crop_box.npy  (R, 4) float32  切り出し内での元の bbox (相対 xyxy)。プロンプトのマスクに使う

使い方:
  python tools/build_vp_crops.py --vp-cache /data2/kato/dataset/vp_cache_coco
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

_ARGS: dict = {}


_FILL = (124, 116, 104)  # ImageNet の平均色


def _square_side(lo, hi, side, size):
    """1 軸: [lo, hi] を中心に長さ side の区間を置き、可能なら [0, size] 内へずらす。"""
    a = (lo + hi) / 2 - side / 2
    if side <= size:
        a = min(max(a, 0.0), size - side)
    return a


def _work_square(k):
    path, (x1, y1, x2, y2) = _ARGS["paths"][k], _ARGS["bbox"][k]
    dst = os.path.join(_ARGS["out"], "crops_sq", str(k // 1000), f"{k}.jpg")
    with Image.open(path) as im:
        W, H = im.size
        x2, y2 = min(x2, W), min(y2, H)
        x1, y1 = max(x1, 0.0), max(y1, 0.0)
        side = max(x2 - x1, y2 - y1) * (1 + 2 * _ARGS["context"])
        sx, sy = _square_side(x1, x2, side, W), _square_side(y1, y2, side, H)
        box = [(x1 - sx) / side, (y1 - sy) / side, (x2 - sx) / side, (y2 - sy) / side]
        if not os.path.exists(dst):
            S = _ARGS["size"]
            r = S / side
            ix1, iy1 = max(sx, 0.0), max(sy, 0.0)
            ix2, iy2 = min(sx + side, float(W)), min(sy + side, float(H))
            px1, py1 = int(round((ix1 - sx) * r)), int(round((iy1 - sy) * r))
            px2, py2 = int(round((ix2 - sx) * r)), int(round((iy2 - sy) * r))
            canvas = Image.new("RGB", (S, S), _FILL)
            part = im.convert("RGB").resize((max(1, px2 - px1), max(1, py2 - py1)), Image.BICUBIC,
                                            box=(ix1, iy1, ix2, iy2))
            canvas.paste(part, (px1, py1))
            tmp = dst + ".tmp"
            canvas.save(tmp, format="JPEG", quality=95, subsampling=0)
            os.replace(tmp, dst)
    return k, np.clip(np.array(box, dtype=np.float32), 0, 1)


def _work(k):
    path, (x1, y1, x2, y2) = _ARGS["paths"][k], _ARGS["bbox"][k]
    dst = os.path.join(_ARGS["out"], "crops", str(k // 1000), f"{k}.jpg")
    with Image.open(path) as im:
        W, H = im.size
        cw, ch = (x2 - x1) * _ARGS["context"], (y2 - y1) * _ARGS["context"]
        cx1, cy1 = max(0.0, x1 - cw), max(0.0, y1 - ch)
        cx2, cy2 = min(float(W), x2 + cw), min(float(H), y2 + ch)
        box = [(x1 - cx1) / (cx2 - cx1), (y1 - cy1) / (cy2 - cy1),
               (min(x2, W) - cx1) / (cx2 - cx1), (min(y2, H) - cy1) / (cy2 - cy1)]
        if not os.path.exists(dst):
            S = _ARGS["size"]
            crop = im.convert("RGB").resize((S, S), Image.BICUBIC, box=(cx1, cy1, cx2, cy2))
            tmp = dst + ".tmp"
            crop.save(tmp, format="JPEG", quality=95, subsampling=0)
            os.replace(tmp, dst)
    return k, np.clip(np.array(box, dtype=np.float32), 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vp-cache", default="/data2/kato/dataset/vp_cache_coco")
    p.add_argument("--split", choices=["train", "val", "both"], default="both")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--context", type=float, default=0.1, help="bbox を各辺に広げる割合 (bbox の幅・高さに対して)")
    p.add_argument("--square", action="store_true", help="縦横比を保った正方形の切り出し (crops_sq/)")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    for split in (["val", "train"] if args.split == "both" else [args.split]):
        d = os.path.join(args.vp_cache, split)
        r = np.load(os.path.join(d, "refs.npz"))
        t = np.load(os.path.join(d, "targets.npz"))
        img_path = {int(i): q for i, q in zip(t["image_id"], json.load(open(os.path.join(d, "target_paths.json"))))}
        if os.path.exists(os.path.join(d, "ref_paths.json")):
            img_path.update({int(k): v for k, v in json.load(open(os.path.join(d, "ref_paths.json"))).items()})
        R = len(r["ann_id"])
        sub, box_name, fn = ("crops_sq", "crop_box_sq.npy", _work_square) if args.square else \
            ("crops", "crop_box.npy", _work)
        _ARGS.update(paths=[img_path[int(i)] for i in r["image_id"]], bbox=r["bbox"], out=d,
                     size=args.size, context=args.context)
        for b in range((R - 1) // 1000 + 1):
            os.makedirs(os.path.join(d, sub, str(b)), exist_ok=True)
        boxes = np.zeros((R, 4), dtype=np.float32)
        t0 = time.time()
        with Pool(args.workers) as pool:
            for n, (k, box) in enumerate(pool.imap_unordered(fn, range(R), chunksize=64), 1):
                boxes[k] = box
                if n % 50000 == 0 or n == R:
                    print(f"  [{split}] {n:,}/{R:,}  {time.time() - t0:.0f}s", flush=True)
        np.save(os.path.join(d, box_name), boxes)
        json.dump({"size": args.size, "context": args.context, "square": args.square},
                  open(os.path.join(d, sub, "meta.json"), "w"))
        print(f"[{split}] 完了: {R:,} 件  切り出し内 bbox の面積 平均 "
              f"{((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
