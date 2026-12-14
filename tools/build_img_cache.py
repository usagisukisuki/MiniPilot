"""
build_img_cache.py - 学習用の縮小画像キャッシュを作る

HDD 上の元画像をランダムに読むと DataLoader が I/O 律速になるため、
学習で使う全画像を固定サイズ (size x size) の JPEG (quality=98, 4:4:4) に縮小して保存する。
dataset.py の Resize((S, S)) (縦横比を無視) と同じ縮小を事前に行うだけなので、
学習内容は変わらない (JPEG 再圧縮分の差のみ)。

出力:
  <out>/<sha1[:2]>/<sha1>.jpg  縮小画像 (sha1 は元画像の絶対パス)
  <out>/index.json             {元画像の絶対パス: [W, H]}  (bbox 正規化用の元サイズ)
  <out>/meta.json              {"size": S}

使い方:
  python tools/build_img_cache.py --dataset steervit --size 224 \\
      --out /data2/kato/dataset/img_cache_224
"""

from __future__ import annotations
import argparse
import json
import os
import sys
from multiprocessing import Pool

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dataset as D  # noqa: E402


def _collect_paths(names: list[str]) -> list[str]:
    builders = D._DATASET_BUILDERS
    paths = set()
    for name in names:
        for split in ("train", "val"):
            ds = builders[name](split, {})
            paths.update(os.path.abspath(s["img_path"]) for s in ds.samples)
    return sorted(paths)


def _work(args):
    path, out_root, size = args
    dst = D.image_cache_path(out_root, path)
    try:
        if os.path.exists(dst):
            with Image.open(path) as im:
                return path, list(im.size)
        img = Image.open(path).convert("RGB")
        W, H = img.size
        img = img.resize((size, size), Image.BICUBIC)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp"
        img.save(tmp, format="JPEG", quality=98, subsampling=0)
        os.replace(tmp, dst)
        return path, [W, H]
    except Exception as e:  # noqa: BLE001
        print(f"[skip] {path}: {e}", flush=True)
        return path, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="steervit",
                   help="プリセット名 (dataset.DATASET_PRESETS) またはカンマ区切りのデータセット名")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--vp-cache", default=None,
                   help="カンマ区切りの VP キャッシュ: その train/val の target 画像を追加する (--dataset は無視)")
    args = p.parse_args()

    names = D.DATASET_PRESETS.get(args.dataset) or args.dataset.split(",")
    os.makedirs(args.out, exist_ok=True)
    meta_path = os.path.join(args.out, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            assert json.load(f)["size"] == args.size, "既存キャッシュとサイズが異なる"

    if args.vp_cache:
        paths = sorted({os.path.abspath(q) for r in args.vp_cache.split(",") for sp in ("train", "val")
                        for q in json.load(open(os.path.join(r, sp, "target_paths.json")))})
    else:
        paths = _collect_paths(names)
    print(f"画像 {len(paths):,} 枚 → {args.out} ({args.size}x{args.size})", flush=True)

    index_path = os.path.join(args.out, "index.json")
    index = {}
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)

    todo = [(q, args.out, args.size) for q in paths if q not in index]
    with Pool(args.workers) as pool:
        for i, (path, wh) in enumerate(pool.imap_unordered(_work, todo, chunksize=64), 1):
            if wh is not None:
                index[path] = wh
            if i % 5000 == 0 or i == len(todo):
                print(f"  {i:,}/{len(todo):,}", flush=True)

    with open(index_path + ".tmp", "w") as f:
        json.dump(index, f)
    os.replace(index_path + ".tmp", index_path)
    with open(meta_path, "w") as f:
        json.dump({"size": args.size}, f)
    print(f"完了: index {len(index):,} 枚")


if __name__ == "__main__":
    main()
