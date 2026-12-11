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

--attn-only: 既存キャッシュ (soft.dat 完成済み) に attention map 蒸留用の教師 attention を追加する
  <out>/sa.dat  (N, 12, attn_grid**2) float16  各ブロックの CLS→patch 分布 (model.sa_cls_dist)
  <out>/ca.dat  (N, 6,  attn_grid**2) float16  GCA があるブロック (1,3,...,11) の内容語 CA 分布 (model.ca_content_dist)
  生徒のグリッド (attn_grid, MiniPilot=14) に補間して保存する。完了時に meta.json に has_attn=True を書く
  (途中は has_attn=False なので学習側からは attention なしのキャッシュに見える)。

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
from model import (STEERVIT_GRID, STEERVIT_IMG_SIZE, TINY_VIT_GRID, TINY_VIT_IMG_SIZE,  # noqa: E402
                   _teacher_forward_collect, align_dist)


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
    p.add_argument("--attn-only", action="store_true",
                   help="既存キャッシュに SA/CA (attention map 蒸留用) を追加する")
    p.add_argument("--attn-grid", type=int, default=TINY_VIT_GRID, help="SA/CA を保存するグリッド (生徒のグリッド)")
    args = p.parse_args()
    if args.attn_only:
        return main_attn(args)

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


def main_attn(args):
    meta_path = os.path.join(args.out, "meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"{meta_path} がない: 先に --attn-only なしでヒートマップのキャッシュを作る")
    meta = json.load(open(meta_path))
    if meta.get("has_attn"):
        print("既に SA/CA があります", flush=True); return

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
    N = index.n_rows
    if N != meta["n_samples"] or meta.get("dataset") != args.dataset or meta.get("seed") != args.seed:
        raise ValueError(f"既存キャッシュと設定が違う: cache n={meta['n_samples']} dataset={meta.get('dataset')} "
                         f"seed={meta.get('seed')} / now n={N} dataset={args.dataset} seed={args.seed}")

    from steervit.model import SteerViT
    dev = "cuda"
    teacher = SteerViT.from_pretrained(args.steervit_ckpt, device=dev).eval()
    for q in teacher.parameters():
        q.requires_grad_(False)
    n_prefix = teacher.vision_model.trunk.num_prefix_tokens
    blocks = teacher.vision_model.trunk.blocks
    nb = len(blocks)
    ca_blocks = [i for i, b in enumerate(blocks) if getattr(b, "gated_cross_attn", None) is not None]
    Ta = args.attn_grid ** 2

    # 途中は has_attn=False (学習側は file の有無でなく meta で判定する)
    meta.update({"has_attn": False, "n_blocks": nb, "ca_blocks": ca_blocks, "attn_grid": args.attn_grid,
                 "sa_def": "CLS->patch, head mean, prefix removed, normalized (model.sa_cls_dist)",
                 "ca_def": "patch->content-token mass, head mean, normalized over patches (model.ca_content_dist)"})
    json.dump(meta, open(meta_path, "w"), indent=2)

    sa_path, ca_path = os.path.join(args.out, "sa.dat"), os.path.join(args.out, "ca.dat")
    prog_path = os.path.join(args.out, "progress_attn.json")
    start = 0
    if os.path.exists(prog_path) and os.path.exists(sa_path):
        start = json.load(open(prog_path))["done"]
        mode = "r+"
        print(f"再開: {start:,} 行目から", flush=True)
    else:
        mode = "w+"
    sa_mm = np.memmap(sa_path, dtype="float16", mode=mode, shape=(N, nb, Ta))
    ca_mm = np.memmap(ca_path, dtype="float16", mode=mode, shape=(N, len(ca_blocks), Ta))
    end = min(N, args.max_rows) if args.max_rows else N

    ds = _RowDataset(concat, gidx[:end], sent[:end], index, start)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, collate_fn=_collate)
    r, t0, last_save = start, time.time(), time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for bi, (imgs, texts) in enumerate(loader):
            imgs = imgs.to(dev, non_blocking=True)
            _, sa_d, ca_d = _teacher_forward_collect(teacher, imgs, texts, STEERVIT_IMG_SIZE, n_prefix)
            b = imgs.shape[0]
            sa = torch.stack([align_dist(t, args.attn_grid) for t in sa_d], dim=1)              # (b, nb, Ta)
            ca = torch.stack([align_dist(ca_d[i], args.attn_grid) for i in ca_blocks], dim=1)  # (b, n_ca, Ta)
            sa_mm[r:r + b] = sa.cpu().numpy().astype(np.float16)
            ca_mm[r:r + b] = ca.cpu().numpy().astype(np.float16)
            r += b
            if time.time() - last_save > 300:
                sa_mm.flush(); ca_mm.flush()
                json.dump({"n_samples": N, "done": r}, open(prog_path, "w"))
                last_save = time.time()
            if bi % 100 == 0:
                rate = (r - start) / max(time.time() - t0, 1e-6)
                print(f"  {r:,}/{end:,}  {rate:.0f} rows/s  残り {(end - r) / max(rate, 1e-6) / 3600:.2f}h", flush=True)

    sa_mm.flush(); ca_mm.flush()
    if r >= N:
        meta["has_attn"] = True
        json.dump(meta, open(meta_path, "w"), indent=2)
        if os.path.exists(prog_path):
            os.remove(prog_path)
        print(f"完了: SA/CA {N:,} 行 → {args.out}", flush=True)
    else:
        json.dump({"n_samples": N, "done": r}, open(prog_path, "w"))
        print(f"部分計算: {r:,}/{N:,} 行 (has_attn は False のまま)", flush=True)


if __name__ == "__main__":
    main()
