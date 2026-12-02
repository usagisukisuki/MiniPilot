"""
precompute_teacher.py - SteerViT 教師ヒートマップを事前計算してキャッシュする

学習時のライブ教師 (HeatmapSoftCELoss._steervit_soft) と同じ処理:
  学習と同じ入力画像 (full_img_size, 画像キャッシュ経由) → bicubic で 336px → SteerViT
  → lin_seg_head → softmax (24×24=576)
を、学習データの全「行」について計算して float16 memmap に保存する。
RefCOCO 系は epoch ごとに文をランダムに選ぶため、全文ぶんを持つ (dataset.TeacherRowIndex)。

出力 (model.TeacherCache 形式):
  <out>/soft.dat   (N, 576) float16
  <out>/meta.json  n_samples, teacher_grid, index_mode="rows", dataset, ...
  <out>/progress.json  途中再開用 (完了後に削除)

使い方:
  CUDA_VISIBLE_DEVICES=0 python tools/precompute_teacher.py --dataset steervit \\
      --img-cache /data2/kato/dataset/img_cache_224 \\
      --steervit-ckpt ./pretrained_weights/steervit_dinov2_base.pth \\
      --out /data2/kato/dataset/teacher_cache_steervit
  (中断後は同じコマンドで続きから再開)
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dataset as D  # noqa: E402
from model import STEERVIT_GRID, STEERVIT_IMG_SIZE, TINY_VIT_IMG_SIZE  # noqa: E402


class _RowDataset(Dataset):
    """row 順に (画像, 文) を返す。"""
    def __init__(self, concat, gidx, sent, index: D.TeacherRowIndex, start: int):
        self.concat, self.gidx, self.sent, self.index, self.start = concat, gidx, sent, index, start

    def __len__(self):
        return len(self.gidx) - self.start

    def __getitem__(self, k):
        r = self.start + k
        g = int(self.gidx[r])
        img, _, text = self.concat[g]
        j = int(self.sent[r])
        if j >= 0:
            si, li = self.index.locate(g)
            text = self.index.subs[si].samples[li]["sents"][j]
        return img, text


def _collate(batch):
    imgs, texts = zip(*batch)
    return torch.stack(imgs), list(texts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="steervit")
    p.add_argument("--out", required=True)
    p.add_argument("--steervit-ckpt", required=True)
    p.add_argument("--img-cache", default=None)
    p.add_argument("--full-img-size", type=int, default=TINY_VIT_IMG_SIZE,
                   help="学生の入力サイズ (学習時に教師へ渡る画像のサイズ)")
    p.add_argument("--coco-root", default=D.COCO_ROOT)
    p.add_argument("--vg-root", default=D.VG_ROOT)
    p.add_argument("--gqa-root", default=D.GQA_ROOT)
    p.add_argument("--dam-root", default=D.DAM_ROOT)
    p.add_argument("--mapillary-root", default=D.MAPILLARY_ROOT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-rows", type=int, default=None, help="動作確認用: 先頭 N 行だけ")
    args = p.parse_args()

    if args.img_cache:
        D.set_image_cache(args.img_cache)
    train_loader, _ = D.build_loaders(
        dataset=args.dataset, full_img_size=args.full_img_size, batch_size=1,
        num_workers=0, coco_root=args.coco_root, vg_root=args.vg_root, gqa_root=args.gqa_root,
        dam_root=args.dam_root, mapillary_root=args.mapillary_root, seed=args.seed, max_val=1,
    )
    concat = train_loader.dataset
    index  = D.TeacherRowIndex(concat)
    gidx, sent = index.enumerate_rows()
    N, T = index.n_rows, STEERVIT_GRID ** 2
    print(f"rows: {N:,}  (sub rows: {index.sub_rows})", flush=True)

    os.makedirs(args.out, exist_ok=True)
    soft_path = os.path.join(args.out, "soft.dat")
    prog_path = os.path.join(args.out, "progress.json")
    meta = {
        "n_samples": N, "teacher_grid": STEERVIT_GRID, "n_blocks": 0, "ca_valid": [],
        "index_mode": "rows", "dataset": args.dataset, "split": "train",
        "sub_rows": index.sub_rows, "full_img_size": args.full_img_size,
        "teacher_img_size": STEERVIT_IMG_SIZE, "steervit_ckpt": os.path.realpath(args.steervit_ckpt),
        "seed": args.seed, "img_cache": args.img_cache,
    }

    start = 0
    if os.path.exists(prog_path) and os.path.exists(soft_path):
        prog = json.load(open(prog_path))
        if prog["n_samples"] != N:
            raise ValueError(f"既存の途中結果と行数が違う: {prog['n_samples']} vs {N}")
        start = prog["done"]
        mm = np.memmap(soft_path, dtype="float16", mode="r+", shape=(N, T))
        print(f"再開: {start:,} 行目から", flush=True)
    else:
        mm = np.memmap(soft_path, dtype="float16", mode="w+", shape=(N, T))
    end = min(N, args.max_rows) if args.max_rows else N

    from steervit.model import SteerViT
    dev = "cuda"
    teacher = SteerViT.from_pretrained(args.steervit_ckpt, device=dev).eval()
    for q in teacher.parameters():
        q.requires_grad_(False)
    n_prefix = teacher.vision_model.trunk.num_prefix_tokens
    meta["teacher_num_prefix"] = n_prefix

    ds = _RowDataset(concat, gidx[:end], sent[:end], index, start)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, collate_fn=_collate)

    r, t0, last_save = start, time.time(), time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for bi, (imgs, texts) in enumerate(loader):
            imgs = imgs.to(dev, non_blocking=True)
            timgs = F.interpolate(imgs, size=(STEERVIT_IMG_SIZE, STEERVIT_IMG_SIZE),
                                  mode="bicubic", align_corners=False)
            tf = teacher.forward(timgs, texts)
            logits = teacher.lin_seg_head(tf[:, n_prefix:, :]).squeeze(-1)
            soft = F.softmax(logits.float(), dim=-1)
            b = soft.shape[0]
            mm[r:r + b] = soft.cpu().numpy().astype(np.float16)
            r += b
            if time.time() - last_save > 300:
                mm.flush()
                json.dump({"n_samples": N, "done": r}, open(prog_path, "w"))
                last_save = time.time()
            if bi % 100 == 0:
                el = time.time() - t0
                rate = (r - start) / max(el, 1e-6)
                print(f"  {r:,}/{end:,}  {rate:.0f} rows/s  残り {(end - r) / max(rate, 1e-6) / 3600:.2f}h",
                      flush=True)

    mm.flush()
    if r >= N:
        json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
        if os.path.exists(prog_path):
            os.remove(prog_path)
        print(f"完了: {N:,} 行 → {args.out}", flush=True)
    else:
        json.dump({"n_samples": N, "done": r}, open(prog_path, "w"))
        print(f"部分計算: {r:,}/{N:,} 行 (meta.json は未作成)", flush=True)


if __name__ == "__main__":
    main()
