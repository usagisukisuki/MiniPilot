"""学習で読むキャッシュ (teacher / mask / 画像) を順に読み、OS のページキャッシュに乗せる。
ランダム読み出しでディスク待ちになるのを防ぐ。使い方: bash tools/run_gpu0.sh tools/warm_cache.py [dir ...]
/data2 は HDD なので、ファイルを inode 番号順 (ext4 ではディスク上の並びに近い) に読んでシークを減らす。"""
import os
import sys
import time

DIRS = sys.argv[1:] or ["/data2/kato/dataset/teacher_cache_steervit", "/data2/kato/dataset/mask_cache_steervit",
                        "/data2/kato/dataset/img_cache_224"]
SKIP = ("attn",)      # attention の教師 (--attn-distil なしでは読まない) は飛ばす

for d in DIRS:
    t, b = time.time(), 0
    files = []
    for root, _, names in os.walk(d):
        for f in names:
            if any(s in f for s in SKIP):
                continue
            p = os.path.join(root, f)
            files.append((os.stat(p).st_ino, p))
    files.sort()
    print(f"{d}: {len(files)} files listed  {time.time() - t:.0f}s", flush=True)
    for k, (_, p) in enumerate(files, 1):
        with open(p, "rb") as fh:
            while chunk := fh.read(1 << 24):
                b += len(chunk)
        if k % 50000 == 0:
            print(f"  {k}/{len(files)}  {b / 2**30:.1f} GiB  {time.time() - t:.0f}s", flush=True)
    print(f"{d}: {len(files)} files  {b / 2**30:.1f} GiB  {time.time() - t:.0f}s", flush=True)
