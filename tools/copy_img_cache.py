"""
copy_img_cache.py - 縮小画像キャッシュを HDD から SSD へ写す

HDD ではランダム読みが遅いので、ディレクトリ・inode の順に読む。写し終えたファイルは飛ばすので、途中から再開できる。

使い方: python tools/copy_img_cache.py <元> <先>
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def copy(q):
    src, dst, size = q
    if not (os.path.exists(dst) and os.path.getsize(dst) == size):
        with open(src, "rb") as f:
            b = f.read()
        with open(dst + ".tmp", "wb") as f:
            f.write(b)
        os.replace(dst + ".tmp", dst)
    assert os.path.getsize(dst) == size, dst
    return size


def main():
    src, dst, t0, total, count = sys.argv[1], sys.argv[2], time.time(), 0, 0
    os.makedirs(dst, exist_ok=True)
    es = list(os.scandir(src))
    dirs = sorted((e for e in es if e.is_dir()), key=lambda e: e.inode())
    with ThreadPoolExecutor(4) as ex:
        for i, d in enumerate([None, *dirs]):
            fs = [e for e in (es if d is None else os.scandir(d.path)) if e.is_file()]
            out = dst if d is None else os.path.join(dst, d.name)
            os.makedirs(out, exist_ok=True)
            for n in ex.map(copy, [(e.path, os.path.join(out, e.name), e.stat().st_size) for e in sorted(fs, key=lambda e: e.inode())]):
                total, count = total + n, count + 1
            if i % 16 == 0 or i == len(dirs):
                print(f"  {i}/{len(dirs)}  {count:,} 枚  {total / 1e9:.1f} GB  {time.time() - t0:.0f} s", flush=True)
    print("完了", flush=True)


if __name__ == "__main__":
    main()
