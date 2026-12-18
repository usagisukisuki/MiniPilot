"""
train.py - TinySteerViT 学習スクリプト

損失:
  HeatmapSoftCE(teacher=SteerViT pretrained / GT bbox mask, student=TinySteerViT)

学習対象:
  TinySteerViT の connector / gated_cross_attn / lin_seg_head のみ。
  Vision backbone / テキストエンコーダは凍結。

出力 (--out ディレクトリ):
  logs/train.log    : タイムスタンプ付き学習ログ
  epochs/epoch_XXX.pth : 毎エポックのチェックポイント
  history.json      : エポックごとの loss 記録
  best_model.pth    : val_loss 最良チェックポイント
  vis/epoch_NNN.png : heatmap 可視化 (--vis-every で制御)

presence (--presence-index): 物体が写っていない (画像, テキスト) の組も学習する。
  s = log mean exp(z) (z: パッチのロジット) を「写っている」スコアとし、
  L = L_heat (通常のデータ) + w · BCE(σ(s), y) (通常のデータ y=1 + PresenceDataset のポジ / ネガ)。
  L_heat は z の全体の高さに無関係なので、高さは BCE だけが決める。
  best_model は val_loss (L_heat) + w · val の BCE (COCO val2017 の固定の組) で選ぶ。

使用例:
  python train.py --dataset refcoco
  python train.py --dataset all --vision-encoder dinov3_vits --text-encoder minilm-l6 \\
                  --teacher bbox --out ./result/ckpts_dinov3_minilm

--vis-samples JSON フォーマット:
  [{"img_path": "/path/img.jpg", "text": "person on the left"}, ...]
"""

from __future__ import annotations
import argparse
import json
import logging
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torchvision import transforms

from dataset import PresenceDataset, PresenceValDataset, build_loaders, presence_collate
from model import (
    presence_score,
    HeatmapSoftCELoss,
    MultiTeacherCache,
    TeacherCache,
    TinySteerViT,
    parse_gca_blocks,
    TEXT_ENCODERS,
    VISION_ENCODERS,
    STEERVIT_CKPT,
    STEERVIT_GRID,
    STEERVIT_IMG_SIZE,
    bbox_to_patch_dist,
    steervit_heatmap_from_text,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_FULL_MEAN = (0.485, 0.456, 0.406)
_FULL_STD  = (0.229, 0.224, 0.225)

# ─── Logging ──────────────────────────────────────────────────────────────────

def setup_logger(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger("tinyvit_steer")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out_dir / "logs" / "train.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


# ─── Probe 収集 ───────────────────────────────────────────────────────────────

def collect_probes_from_loader(val_loader, n: int) -> list[dict]:
    probes = []
    for full_imgs, bbox_rels, texts in val_loader:
        for i in range(full_imgs.shape[0]):
            probes.append({
                "full_tensor": full_imgs[i].clone(),
                "bbox_rel":    bbox_rels[i].clone(),
                "text":        texts[i],
            })
            if len(probes) >= n:
                return probes
    return probes


def load_probes_from_json(json_path: str, full_transform) -> list[dict]:
    from PIL import Image as PILImage
    with open(json_path, encoding="utf-8") as f:
        entries = json.load(f)
    probes = []
    for e in entries:
        bbox = e.get("bbox")
        probes.append({
            "full_tensor": full_transform(PILImage.open(e["img_path"]).convert("RGB")),
            "bbox_rel":    torch.tensor(bbox, dtype=torch.float32) if bbox else torch.tensor([0., 0., 1., 1.]),
            "text":        e["text"],
        })
    return probes


# ─── 可視化 ───────────────────────────────────────────────────────────────────

def _tensor_to_display(t: torch.Tensor) -> np.ndarray:
    t = t.cpu().float()
    t = (t - t.min()) / (t.max() - t.min() + 1e-6)
    return (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def _heatmap_overlay(img_np, heatmap_flat, grid=14, alpha=0.55, cmap="inferno"):
    from matplotlib import cm as mplcm
    from PIL import Image as PILImage
    H, W     = img_np.shape[:2]
    heat     = heatmap_flat.reshape(grid, grid)
    heat     = (heat - heat.min()) / (heat.max() - heat.min() + 1e-6)
    heat_pil = PILImage.fromarray((heat * 255).astype(np.uint8), mode="L")
    heat_pil = heat_pil.resize((W, H), PILImage.BILINEAR)
    heat_np  = np.array(heat_pil) / 255.0
    colored  = mplcm.get_cmap(cmap)(heat_np)[:, :, :3]
    return (alpha * colored * 255 + (1 - alpha) * img_np).clip(0, 255).astype(np.uint8)


def _draw_bbox(img_np, bbox_rel):
    import copy
    img = copy.deepcopy(img_np)
    H, W = img.shape[:2]
    x1 = int(bbox_rel[0].item() * W); y1 = int(bbox_rel[1].item() * H)
    x2 = int(bbox_rel[2].item() * W); y2 = int(bbox_rel[3].item() * H)
    img[y1:y2, x1:min(x1+2, W)] = [255, 255, 0]
    img[y1:y2, max(x2-2, 0):x2] = [255, 255, 0]
    img[y1:min(y1+2, H), x1:x2] = [255, 255, 0]
    img[max(y2-2, 0):y2, x1:x2] = [255, 255, 0]
    return img


@torch.no_grad()
def run_visualization(sv, sv_teacher, probes, epoch, out_dir, device, logger, teacher_mode="steervit"):
    if not probes:
        return
    student_num_prefix = sv.vision_model.trunk.num_prefix_tokens
    n_cols       = 4 if teacher_mode == "both" else 3
    n            = len(probes)
    was_training = sv.training
    sv.eval()

    fig, axes = plt.subplots(n, n_cols, figsize=(5 * n_cols, 5 * n), squeeze=False)
    for row, probe in enumerate(probes):
        full_t   = probe["full_tensor"].unsqueeze(0).to(device)
        bbox_rel = probe["bbox_rel"]
        text     = probe["text"]
        full_np  = _tensor_to_display(probe["full_tensor"])
        full_box = _draw_bbox(full_np, bbox_rel)

        student_heat = steervit_heatmap_from_text(sv, full_t, [text], student_num_prefix)[0].cpu().numpy()
        axs = axes[row]
        axs[0].imshow(full_box)
        axs[0].set_title(f'"{text}"', fontsize=9)

        col = 1
        if teacher_mode in ("steervit", "both") and sv_teacher is not None:
            teacher_num_prefix = sv_teacher.vision_model.trunk.num_prefix_tokens
            teacher_t = F.interpolate(full_t, size=(STEERVIT_IMG_SIZE, STEERVIT_IMG_SIZE),
                                      mode="bicubic", align_corners=False)
            sv_heat = steervit_heatmap_from_text(sv_teacher, teacher_t, [text], teacher_num_prefix)[0].cpu().numpy()
            axs[col].imshow(_heatmap_overlay(full_np, sv_heat, grid=STEERVIT_GRID))
            axs[col].set_title(f"teacher (SteerViT)\nmax={sv_heat.max():.3f}  mean={sv_heat.mean():.3f}", fontsize=9)
            col += 1

        if teacher_mode in ("bbox", "both"):
            bbox_dist = bbox_to_patch_dist(bbox_rel.unsqueeze(0).to(device), sv.grid_size)[0].cpu().numpy()
            axs[col].imshow(_heatmap_overlay(full_np, bbox_dist, grid=sv.grid_size))
            axs[col].set_title("teacher (bbox mask)", fontsize=9)
            col += 1

        axs[col].imshow(_heatmap_overlay(full_np, student_heat, grid=sv.grid_size))
        axs[col].set_title(f"student (TinySteerViT)\nmax={student_heat.max():.3f}  mean={student_heat.mean():.3f}", fontsize=9)
        for ax in axs:
            ax.axis("off")

    fig.suptitle(f"Epoch {epoch}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    vis_dir   = out_dir / "vis"
    vis_dir.mkdir(exist_ok=True)
    save_path = vis_dir / f"epoch_{epoch:03d}.png"
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    sv.train(was_training)
    logger.info(f"  可視化保存: {save_path}")


# ─── Config loader ────────────────────────────────────────────────────────────

def _load_yaml(path: str) -> dict[str, Any]:
    try:
        import yaml
    except ImportError:
        raise SystemExit("PyYAML が必要です: pip install pyyaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _config_defaults(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    cfg = _load_yaml(config_path)
    defaults: dict[str, Any] = {}
    defaults.update(cfg.get("paths", {}))
    defaults.update(cfg.get("train", {}))
    return {k: v for k, v in defaults.items() if v is not None}


# ─── Argument parser ──────────────────────────────────────────────────────────

def parse_args():
    # 1st pass: --config のみ先読み
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    pre_args, _ = pre.parse_known_args()
    cfg_defaults = _config_defaults(pre_args.config)

    p = argparse.ArgumentParser(description="TinySteerViT 学習")
    p.add_argument("--config", type=str, default=None)
    # ── Paths ──────────────────────────────────────────────────────────────
    p.add_argument("--coco-root",     type=str, default="/data2/kato/dataset/coco")
    p.add_argument("--vg-root",       type=str, default="/data2/kato/dataset/vg")
    p.add_argument("--gqa-root",      type=str, default="/data2/kato/dataset/GQA")
    p.add_argument("--dam-root",      type=str, default="/data2/kato/dataset/dam")
    p.add_argument("--mapillary-root", type=str, default="/data2/kato/dataset/mapillary")
    p.add_argument("--img-cache",     type=str, default=None,
                   help="tools/build_img_cache.py で作った縮小画像キャッシュ (I/O 律速対策)")
    p.add_argument("--vg-per-epoch",  type=int, default=None,
                   help="VG を 1 epoch あたりこの件数だけランダムに使う (毎 epoch 選び直し)")
    p.add_argument("--augment",       action="store_true", default=False,
                   help="学習時に bbox を含むランダムクロップ + 明るさ/コントラストのジッタ")
    p.add_argument("--warmup-epochs", type=float, default=0.0,
                   help=">0 で線形 warmup (この epoch 数) → cosine を step 単位で行う。0 は従来の epoch 単位 cosine")
    p.add_argument("--steervit-ckpt", type=str, default=STEERVIT_CKPT)
    # ── Model / teacher ────────────────────────────────────────────────────
    p.add_argument("--teacher",  type=str,   default="steervit",
                   choices=["steervit", "bbox", "both"])
    p.add_argument("--no-pretrained-backbone", action="store_true", default=False)
    p.add_argument("--gca-mask", action=argparse.BooleanOptionalAction, default=True,
                   help="GCA で text の padding トークンをマスクする (--no-gca-mask で旧挙動)")
    p.add_argument("--gca-pos", type=str, default="pre", choices=["pre", "post"],
                   help="GCA の位置: pre = 各ブロックの self-attn の前 (SteerViT と同じ) / post = ブロックの後 (旧)")
    p.add_argument("--gca-blocks", type=str, default="all",
                   help='GCA を置くブロック (ViT 系のみ): all / odd / even / "6-11" / "1,3,5" / "0,6-11"')
    p.add_argument("--connector", type=str, default="linear", choices=["linear", "mlp"],
                   help="テキスト特徴の connector: linear (旧) / mlp (Linear→GELU→Linear、隠れ層 4×d_vis、SteerViT と同じ形)")
    p.add_argument("--gca-heads", type=int, default=4,
                   help="GCA のヘッド数 (ViT 系のみ)。内部次元は embed_dim のまま (パラメータ数は変わらない)")
    p.add_argument("--text-encoder", type=str, default="distilroberta",
                   choices=list(TEXT_ENCODERS))
    p.add_argument("--vision-encoder", type=str, default="vit_tiny",
                   choices=list(VISION_ENCODERS))
    # ── Data ───────────────────────────────────────────────────────────────
    p.add_argument("--dataset",   type=str, default="refcoco",
                   choices=["refcoco", "refcoco+", "refcocog", "vg", "gqa", "lvis", "mapillary", "coco", "all", "steervit"])
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--max-val",   type=int, default=None)
    # ── Training ───────────────────────────────────────────────────────────
    p.add_argument("--epochs",       type=int,   default=50)
    p.add_argument("--batch-size",     type=int,   default=64)
    p.add_argument("--grad-accum",    type=int,   default=1,
                   help="勾配累積回数。実効バッチ = batch-size x grad-accum")
    p.add_argument("--val-batch-size", type=int,   default=16,
                   help="val loader batch size (teacher runs live; smaller avoids OOM)")
    p.add_argument("--lr",           type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--num-workers",  type=int,   default=4)
    p.add_argument("--out",          type=str,   default="./result/ckpts")
    p.add_argument("--resume",       type=str,   default=None)
    p.add_argument("--amp",          action="store_true", default=True)
    p.add_argument("--seed",         type=int,   default=42)
    # ── Visualisation ──────────────────────────────────────────────────────
    p.add_argument("--vis-every",   type=int, default=5)
    p.add_argument("--vis-n",       type=int, default=4)
    p.add_argument("--vis-samples", type=str, default=None)
    # ── Attention distillation ────────────────────────────────────────────
    p.add_argument("--mid-sup-blocks", type=str, default=None,
                   help='中間層の教師づけをするブロック ("8-10" など、--gca-blocks と同じ書式)。'
                        "そのブロックの出力に final norm + lin_seg_head をかけたヒートマップも教師に合わせる")
    p.add_argument("--mid-sup-weight", type=float, default=0.0,
                   help="中間層の教師づけの重み (ブロック平均の soft CE にかける)。0 で無効")
    p.add_argument("--attn-distil", action="store_true", default=False)
    p.add_argument("--attn-weight", type=float, default=1.0)
    p.add_argument("--sa-weight",   type=float, default=1.0)
    p.add_argument("--ca-weight",   type=float, default=1.0)
    # ── Teacher cache ─────────────────────────────────────────────────────
    p.add_argument("--teacher-cache", type=str, default=None,
                   help="事前計算済み教師キャッシュディレクトリ")
    p.add_argument("--teacher-cache-ram", action=argparse.BooleanOptionalAction, default=None,
                   help="教師キャッシュを RAM に読み込む (HDD のランダム読み対策)。未指定なら --attn-distil 時のみ有効")
    p.add_argument("--mask-cache", type=str, default=None,
                   help="物体マスクの被覆率キャッシュ (tools/precompute_mask.py)。教師を q·(被覆率+eps) で絞る。"
                        "--teacher steervit + --teacher-cache が必要。val loss は絞らない教師で計算する")
    p.add_argument("--presence-index", type=str, default=None,
                   help="presence の索引 (tools/build_presence_index.py の出力)。指定すると写っていない組も学習する")
    p.add_argument("--presence-weight", type=float, default=0.5, help="BCE の重み w")
    p.add_argument("--presence-topk", type=int, default=0,
                   help="presence のスコアを上位 k パッチの log mean exp にする (0 = 全パッチ)。model.presence_score")
    p.add_argument("--presence-batch", type=int, default=64, help="マイクロバッチごとの presence の件数")
    p.add_argument("--presence-neg-frac", type=float, default=2 / 3, help="presence のうちネガの割合")
    p.add_argument("--presence-expr-frac", type=float, default=0.5, help="ネガのうち表現 (RefCOCO) の割合")
    p.add_argument("--mask-eps", type=float, default=0.1,
                   help="--mask-cache でマスク外のパッチに残す重み")

    # 優先順位: CLI引数 > config.yaml > ハードコードデフォルト
    p.set_defaults(**cfg_defaults)
    return p.parse_args()


# ─── Epoch ────────────────────────────────────────────────────────────────────

def run_epoch(sv, heatmap_crit, loader, optimizer, scaler, device, train,
              use_cache=False, print_every=50, amp_dtype=torch.float32, grad_accum=1,
              step_scheduler=None, components: dict | None = None,
              presence_iter=None, presence_weight: float = 0.0):
    """components に dict を渡すと、損失の内訳 (heatmap / sa / ca / pres) のエポック平均を書き込む。
    presence_iter (学習時のみ): マイクロバッチごとに (画像, ラベル, テキスト) を 1 つ取り、
    通常のデータ (y=1) と合わせた BCE(σ(s), y) を presence_weight 倍して足す。"""
    sv.train(train)
    comp_sums    = {"heatmap": 0.0, "sa": 0.0, "ca": 0.0, "mid": 0.0, "pres": 0.0}
    total_loss   = 0.0
    n_batches    = 0
    n_nan        = 0
    n_total      = len(loader)
    trainable_params = [p for p in sv.parameters() if p.requires_grad]
    need_bbox    = heatmap_crit.teacher_mode in ("bbox", "both")
    phase        = "train" if train else "val"
    amp_enabled  = amp_dtype != torch.float32
    t0           = time.time()
    n_micro      = 0
    if train:
        optimizer.zero_grad(set_to_none=True)

    for batch in loader:
        if use_cache and train:
            full_imgs, bbox_rels, texts, sample_ids = batch
            sample_ids = sample_ids.tolist()
        else:
            full_imgs, bbox_rels, texts = batch
            sample_ids = None
        full_imgs = full_imgs.to(device, non_blocking=True)
        bboxes    = bbox_rels.to(device, non_blocking=True) if need_bbox else None
        with autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
            loss = heatmap_crit(full_imgs, list(texts), bboxes=bboxes, sample_ids=sample_ids,
                                compute_attn=train)
            pres_loss = None
            if train and presence_iter is not None:
                p_imgs, p_y, p_texts = next(presence_iter)
                p_imgs = p_imgs.to(device, non_blocking=True)
                p_feats = sv(p_imgs, list(p_texts))
                p_logits = sv.lin_seg_head(p_feats[:, heatmap_crit.num_prefix:]).squeeze(-1)
                k = getattr(sv, "presence_topk", 0)
                s = torch.cat([presence_score(heatmap_crit.last_logits, k), presence_score(p_logits, k)])
                y = torch.cat([torch.ones(len(texts), device=device), p_y.to(device)])
                pres_loss = F.binary_cross_entropy_with_logits(s, y)
                loss = loss + presence_weight * pres_loss
        if torch.isnan(loss) or torch.isinf(loss):
            n_nan += 1
            if n_nan <= 5:
                print(f"  [{phase}] NaN/Inf loss detected (batch {n_batches + 1}), skipping", flush=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            continue
        if train:
            # grad_accum > 1: grad_accum 個のマイクロバッチで勾配を累積してから 1 step
            n_micro += 1
            loss_b = loss / grad_accum
            if scaler is not None:
                scaler.scale(loss_b).backward()
            else:
                loss_b.backward()
            if n_micro % grad_accum == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if step_scheduler is not None:
                    step_scheduler.step()   # warmup 使用時は optimizer step ごとに lr 更新
        total_loss += loss.item()
        n_batches  += 1
        comp_sums["heatmap"] += heatmap_crit.last_heatmap_loss
        comp_sums["sa"]      += heatmap_crit.last_sa_loss
        comp_sums["ca"]      += heatmap_crit.last_ca_loss
        comp_sums["mid"]     += heatmap_crit.last_mid_loss
        if pres_loss is not None:
            comp_sums["pres"] += pres_loss.item()
        if n_batches % print_every == 0 or n_batches == n_total:
            elapsed = time.time() - t0
            avg_loss = total_loss / n_batches
            nan_info = f"  nan_skipped={n_nan}" if n_nan > 0 else ""
            pres_info = f"  pres={comp_sums['pres'] / n_batches:.4f}" if presence_iter is not None and train else ""
            print(
                f"  [{phase}] {n_batches:4d}/{n_total}  loss={avg_loss:.4f}{pres_info}  {elapsed:.0f}s{nan_info}",
                flush=True,
            )
    if components is not None:
        components.update({k: v / max(n_batches, 1) for k, v in comp_sums.items()})
    return total_loss / max(n_batches, 1)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """ポジのスコアがネガより高い組の割合 (同点は 0.5)。"""
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    # 同点は平均順位
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def evaluate_presence(sv, loader, num_prefix: int, device, amp_dtype) -> dict:
    """presence の val: BCE、AUROC (ポジ名 vs ネガ名 / ポジ名 vs ネガ表現)、s>0 の正解率。"""
    sv.eval()
    ss, ys = [], []
    for imgs, y, texts in loader:
        with autocast("cuda", enabled=amp_dtype != torch.float32, dtype=amp_dtype):
            f = sv(imgs.to(device, non_blocking=True), list(texts))
            z = sv.lin_seg_head(f[:, num_prefix:]).squeeze(-1)
        ss.append(presence_score(z, getattr(sv, "presence_topk", 0)).cpu())
        ys.append(y)
    s, y = torch.cat(ss), torch.cat(ys)
    kinds = np.array([it[3] for it in loader.dataset.items])
    sn, yn = s.numpy(), y.numpy()
    pos = sn[yn == 1]
    return {
        "bce":        float(F.binary_cross_entropy_with_logits(s, y)),
        "auroc_name": auroc(pos, sn[(yn == 0) & (kinds == "name")]),
        "auroc_expr": auroc(pos, sn[(yn == 0) & (kinds == "expr")]),
        "acc":        float(((sn > 0) == (yn == 1)).mean()),
    }


# ─── メイン ───────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(out_dir)
    logger.info("=" * 60)
    logger.info(f"Device: {DEVICE}  AMP: {args.amp}  teacher: {args.teacher}  text_encoder: {args.text_encoder}  vision_encoder: {args.vision_encoder}")
    logger.info(f"Args: {json.dumps(vars(args), ensure_ascii=False)}")

    # ── TinySteerViT (student) ────────────────────────────────────────────
    logger.info(f"TinySteerViT 構築中... (text_encoder={args.text_encoder}, vision_encoder={args.vision_encoder})")
    sv = TinySteerViT(
        pretrained_backbone=not args.no_pretrained_backbone,
        text_encoder=args.text_encoder,
        vision_encoder=args.vision_encoder,
        gca_mask=args.gca_mask,
        gca_pos=args.gca_pos,
        gca_blocks=args.gca_blocks,
        gca_heads=args.gca_heads,
        connector=args.connector,
    ).to(DEVICE)
    sv.presence_topk = args.presence_topk   # model.presence_score の topk (test.load_tiny も ckpt の args から設定)
    gca_blk = getattr(sv.vision_model, "gca_blocks", None)
    logger.info(f"  GCA: padding mask={args.gca_mask}  position={args.gca_pos}  blocks={gca_blk}  "
                f"heads={args.gca_heads}  connector={args.connector}")

    for name, param in sv.named_parameters():
        param.requires_grad_(
            "connector" in name or "gated_cross_attn" in name or "lin_seg_head" in name
        )

    n_trainable = sum(p.numel() for p in sv.parameters() if p.requires_grad)
    n_total     = sum(p.numel() for p in sv.parameters())
    logger.info(f"  学習パラメータ: {n_trainable:,} / {n_total:,}")

    # ── SteerViT teacher ─────────────────────────────────────────────────
    if args.teacher in ("steervit", "both"):
        logger.info(f"SteerViT teacher ロード中: {args.steervit_ckpt}")
        from steervit.model import SteerViT
        sv_teacher = SteerViT.from_pretrained(args.steervit_ckpt, device=DEVICE)
        sv_teacher.eval()
        for p in sv_teacher.parameters():
            p.requires_grad_(False)
    else:
        logger.info("teacher: bbox mask のみ (SteerViT はロードしない)")
        sv_teacher = None

    # ── Teacher cache ─────────────────────────────────────────────────────
    teacher_cache = None
    use_cache = False
    if args.teacher_cache:
        logger.info(f"TeacherCache ロード中: {args.teacher_cache}")
        if args.dataset == "all":
            teacher_cache = MultiTeacherCache(args.teacher_cache)
        else:
            in_ram = args.teacher_cache_ram if args.teacher_cache_ram is not None else args.attn_distil
            teacher_cache = TeacherCache(args.teacher_cache, in_memory=in_ram)
        use_cache = True
        logger.info(
            f"  n_samples={teacher_cache.meta['n_samples']}"
            f"  has_attn={teacher_cache.has_attn}"
        )

    # ── Data loaders ──────────────────────────────────────────────────────
    if args.img_cache:
        import json as _json
        from dataset import set_image_cache
        with open(Path(args.img_cache) / "meta.json") as f:
            cache_size = _json.load(f)["size"]
        if cache_size != sv.img_size:
            raise ValueError(f"--img-cache のサイズ ({cache_size}) がモデル入力 ({sv.img_size}) と異なる")
        set_image_cache(args.img_cache)
        logger.info(f"画像キャッシュ使用: {args.img_cache} ({cache_size}px)")
    logger.info(f"データローダー作成中... (dataset={args.dataset})")
    train_loader, val_loader = build_loaders(
        dataset        = args.dataset,
        full_img_size  = sv.img_size,
        batch_size     = args.batch_size,
        val_batch_size = args.val_batch_size,
        num_workers    = args.num_workers,
        coco_root      = args.coco_root,
        vg_root        = args.vg_root,
        gqa_root       = args.gqa_root,
        dam_root       = args.dam_root,
        mapillary_root = args.mapillary_root,
        max_train      = args.max_train,
        max_val        = args.max_val,
        seed           = args.seed,
        with_index     = use_cache,
        index_mode     = teacher_cache.meta.get("index_mode", "concat") if use_cache else "concat",
        vg_per_epoch   = args.vg_per_epoch,
        augment        = args.augment,
    )
    if use_cache and teacher_cache.meta.get("index_mode") == "rows":
        n_rows = train_loader.dataset.index.n_rows
        meta   = teacher_cache.meta
        if n_rows != meta["n_samples"] or meta.get("dataset") != args.dataset:
            raise ValueError(f"teacher cache が学習データと一致しない: cache n={meta['n_samples']} "
                             f"dataset={meta.get('dataset')} / 学習 n={n_rows} dataset={args.dataset}")
        logger.info(f"  teacher cache 行数一致: {n_rows:,} (文単位)")

    mask_cache = None
    if args.mask_cache:
        from model import MaskCache
        if not use_cache:
            raise ValueError("--mask-cache には --teacher-cache が必要")
        mask_cache = MaskCache(args.mask_cache)
        mmeta = mask_cache.meta
        if mmeta["n_rows"] != teacher_cache.meta["n_samples"] or mmeta["sub_rows"] != teacher_cache.meta.get("sub_rows"):
            raise ValueError(f"mask cache が teacher cache と一致しない: {mmeta['n_rows']} / {mmeta['sub_rows']}")
        logger.info(f"MaskCache: {args.mask_cache}  masks={mmeta['n_masks']:,}  "
                    f"マスクあり行={int((mask_cache.idx >= 0).sum()):,}/{mmeta['n_rows']:,}  eps={args.mask_eps}")
    if args.vg_per_epoch or args.augment:
        logger.info(f"VG 上限/epoch: {args.vg_per_epoch}  augment: {args.augment}  "
                    f"→ train {len(train_loader.sampler):,} サンプル/epoch")

    # presence: 学習はマイクロバッチごとに presence_batch 件、val は COCO val2017 の固定の組
    presence_loader = presence_val_loader = None
    if args.presence_index:
        from torch.utils.data import DataLoader as _DL
        pds = PresenceDataset(args.presence_index, n_items=len(train_loader) * args.presence_batch,
                              full_img_size=sv.img_size, neg_frac=args.presence_neg_frac,
                              expr_frac=args.presence_expr_frac, seed=args.seed)
        presence_loader = _DL(pds, batch_size=args.presence_batch, shuffle=False, num_workers=args.num_workers,
                              pin_memory=True, collate_fn=presence_collate, drop_last=True,
                              persistent_workers=False)
        pvds = PresenceValDataset(args.presence_index, full_img_size=sv.img_size)
        presence_val_loader = _DL(pvds, batch_size=64, shuffle=False, num_workers=args.num_workers,
                                  pin_memory=True, collate_fn=presence_collate)
        logger.info(f"presence: {args.presence_index}  weight={args.presence_weight}  "
                    f"batch={args.presence_batch}/micro  neg={args.presence_neg_frac:.2f}  "
                    f"expr={args.presence_expr_frac:.2f}  val={len(pvds)}")

    # データセット別の val ローダー (ConcatDataset を分解。順序は build_loaders と同じ)
    from torch.utils.data import ConcatDataset, DataLoader
    from dataset import DATASET_PRESETS
    if isinstance(val_loader.dataset, ConcatDataset):
        val_names = DATASET_PRESETS[args.dataset]
        val_loaders = [
            (n, DataLoader(d, batch_size=val_loader.batch_size, shuffle=False,
                           num_workers=args.num_workers, pin_memory=True,
                           collate_fn=val_loader.collate_fn))
            for n, d in zip(val_names, val_loader.dataset.datasets)
        ]
    else:
        val_loaders = [(args.dataset, val_loader)]

    # ── Loss ──────────────────────────────────────────────────────────────
    attn_weight = args.attn_weight if args.attn_distil else 0.0
    if args.attn_distil and args.teacher == "bbox":
        logger.warning("--attn-distil は steervit / both モードのみ有効。bbox モードでは無視します。")
        attn_weight = 0.0
    heatmap_crit = HeatmapSoftCELoss(
        sv=sv, sv_teacher=sv_teacher,
        grid_size=sv.grid_size, teacher_grid_size=STEERVIT_GRID,
        teacher_img_size=STEERVIT_IMG_SIZE,
        teacher_mode=args.teacher,
        attn_weight=attn_weight,
        sa_weight=args.sa_weight,
        ca_weight=args.ca_weight,
        teacher_cache=teacher_cache,
        mid_sup_blocks=parse_gca_blocks(args.mid_sup_blocks, len(sv.vision_model.trunk.blocks))
                       if args.mid_sup_blocks else None,
        mid_sup_weight=args.mid_sup_weight,
        mask_cache=mask_cache,
        mask_eps=args.mask_eps,
    ).to(DEVICE)
    if heatmap_crit.mid_sup_blocks:
        logger.info(f"  中間層の教師づけ: blocks={heatmap_crit.mid_sup_blocks}  weight={args.mid_sup_weight}")

    resume_ckpt = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=DEVICE, weights_only=False)
        sv_sd = sv.state_dict()
        sv_sd.update(resume_ckpt["sv_state"])
        sv.load_state_dict(sv_sd)
        logger.info(f"  -> {args.resume} から再開 (epoch={resume_ckpt.get('epoch')}  "
                    f"val_loss={resume_ckpt['val_loss']:.4f})")

    # ── Optimizer & Scheduler ─────────────────────────────────────────────
    trainable = [p for p in sv.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader) // args.grad_accum
    per_step_sched  = args.warmup_epochs > 0
    if per_step_sched:
        # 線形 warmup → cosine (eta_min = lr * 0.01)。optimizer step 単位で更新
        warm_steps  = max(1, int(round(args.warmup_epochs * steps_per_epoch)))
        total_steps = args.epochs * steps_per_epoch
        eta = 0.01
        def _lr_lambda(s: int) -> float:
            if s < warm_steps:
                return (s + 1) / warm_steps
            t = min(1.0, (s - warm_steps) / max(1, total_steps - warm_steps))
            return eta + (1 - eta) * 0.5 * (1 + math.cos(math.pi * t))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
        logger.info(f"LR: 線形 warmup {args.warmup_epochs} epoch ({warm_steps:,} step) → cosine  "
                    f"(total {total_steps:,} step)")
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
        )
    # AMP dtype selection: prefer bfloat16 (fp32-range, no loss scaling needed)
    # fp16 overflows on DINOv3/larger models due to larger activation magnitudes
    if args.amp and DEVICE == "cuda":
        if torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
            scaler = None
            logger.info("AMP: bfloat16 (no GradScaler)")
        else:
            amp_dtype = torch.float16
            scaler = GradScaler("cuda")
            logger.info("AMP: float16 + GradScaler")
    else:
        amp_dtype = torch.float32
        scaler = None
        logger.info("AMP: disabled (float32)")

    # ── Probe 収集 ────────────────────────────────────────────────────────
    probes = []
    if args.vis_every > 0:
        if args.vis_samples:
            full_tf = transforms.Compose([
                transforms.Resize((sv.img_size, sv.img_size),
                                  interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(_FULL_MEAN, _FULL_STD),
            ])
            probes = load_probes_from_json(args.vis_samples, full_tf)
            logger.info(f"可視化 probe: {len(probes)} 件 ({args.vis_samples})")
        else:
            probes = collect_probes_from_loader(val_loader, args.vis_n)
            logger.info(f"可視化 probe: {len(probes)} 件 (val set から自動収集)")
        run_visualization(sv, sv_teacher, probes, 0, out_dir, DEVICE, logger, teacher_mode=args.teacher)

    # ── 学習ループ ────────────────────────────────────────────────────────
    history       = []
    best_val_loss = float("inf")
    start_epoch   = 1

    if resume_ckpt is not None:
        start_epoch = resume_ckpt.get("epoch", 0) + 1
        if "optimizer" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
            scheduler.load_state_dict(resume_ckpt["scheduler"])
            if scaler is not None and resume_ckpt.get("scaler") is not None:
                scaler.load_state_dict(resume_ckpt["scaler"])
            logger.info("  -> optimizer / scheduler の状態を復元")
        else:
            # 旧形式 (重みのみ) のチェックポイント: scheduler は epoch 数だけ進めて lr を合わせる。
            # AdamW のモーメントは失われるので最初の数 iter はやや不安定になり得る。
            for _ in range((start_epoch - 1) * (steps_per_epoch if per_step_sched else 1)):
                scheduler.step()
            logger.warning("  -> optimizer 状態なし (旧形式)。scheduler のみ epoch に合わせて進めます")
        # history / best_val_loss は out_dir の history.json から引き継ぐ
        hist_path = out_dir / "history.json"
        if hist_path.exists():
            with open(hist_path, encoding="utf-8") as f:
                history = [h for h in json.load(f) if h.get("epoch", 0) < start_epoch]
        if "best_val_loss" in resume_ckpt:
            best_val_loss = resume_ckpt["best_val_loss"]
        elif history:
            best_val_loss = min(h["val_loss"] for h in history)
        logger.info(f"  -> epoch {start_epoch} から再開  lr={optimizer.param_groups[0]['lr']:.2e}  "
                    f"best_val_loss={best_val_loss:.4f}")
        del resume_ckpt
        if hasattr(train_loader.sampler, "epoch"):
            train_loader.sampler.epoch = start_epoch - 1   # VG サブセットの選び方を続きから

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        # 損失の内訳は train のエポック平均を記録する (val は attn を計算せず last_* を 0 で上書きするため)
        train_comp = {}
        p_iter = None
        if presence_loader is not None:
            presence_loader.dataset.set_epoch(epoch)
            p_iter = iter(presence_loader)
        train_loss = run_epoch(sv, heatmap_crit, train_loader, optimizer, scaler, DEVICE,
                               train=True, use_cache=use_cache, amp_dtype=amp_dtype,
                               grad_accum=args.grad_accum,
                               step_scheduler=scheduler if per_step_sched else None,
                               components=train_comp,
                               presence_iter=p_iter, presence_weight=args.presence_weight)
        del p_iter
        if not per_step_sched:
            scheduler.step()

        # val はデータセット別に計算し、全体はサンプル数で重み付き平均
        val_by_ds = {}
        with torch.no_grad():
            for ds_name, ds_loader in val_loaders:
                val_by_ds[ds_name] = run_epoch(sv, heatmap_crit, ds_loader, None, None, DEVICE,
                                               train=False, use_cache=False, amp_dtype=amp_dtype)
        n_val_total = sum(len(l.dataset) for _, l in val_loaders)
        val_loss = sum(val_by_ds[n] * len(l.dataset) for n, l in val_loaders) / n_val_total
        val_heat = val_loss
        pres_val = None
        if presence_val_loader is not None:
            pres_val = evaluate_presence(sv, presence_val_loader, heatmap_crit.num_prefix, DEVICE, amp_dtype)
            val_loss = val_heat + args.presence_weight * pres_val["bce"]

        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]

        log = {
            "epoch":       epoch,
            "train_loss":  round(train_loss, 4),
            "val_loss":    round(val_loss,   4),
            "val_loss_by_dataset": {k: round(v, 4) for k, v in val_by_ds.items()},
            "lr":          round(lr_now, 8),
            "elapsed_sec": round(elapsed, 1),
        }
        if pres_val is not None:
            log["train_heatmap_loss"]   = round(train_comp["heatmap"], 4)
            log["train_presence_loss"]  = round(train_comp["pres"], 4)
            log["val_heatmap_loss"]     = round(val_heat, 4)
            log["val_presence"]         = {k: round(v, 4) for k, v in pres_val.items()}
        if heatmap_crit.mid_sup_blocks:
            log["train_heatmap_loss"] = round(train_comp["heatmap"], 4)
            log["train_mid_loss"]     = round(train_comp["mid"], 4)
        if attn_weight > 0:
            log["train_heatmap_loss"] = round(train_comp["heatmap"], 4)
            log["train_sa_loss"]      = round(train_comp["sa"], 4)
            log["train_ca_loss"]      = round(train_comp["ca"], 4)
        history.append(log)

        attn_suffix = (
            f"  hmap={train_comp['heatmap']:.4f}"
            f"  sa={train_comp['sa']:.4f}"
            f"  ca={train_comp['ca']:.4f}"
            if attn_weight > 0 else ""
        )
        if heatmap_crit.mid_sup_blocks:
            attn_suffix += f"  hmap={train_comp['heatmap']:.4f}  mid={train_comp['mid']:.4f}" if attn_weight <= 0 \
                           else f"  mid={train_comp['mid']:.4f}"
        logger.info(
            f"[{epoch:3d}/{args.epochs}] "
            f"train={train_loss:.4f}  val={val_loss:.4f}  "
            f"lr={lr_now:.2e}  {elapsed:.1f}s{attn_suffix}"
        )
        if len(val_by_ds) > 1:
            logger.info("        val: " + "  ".join(f"{k}={v:.4f}" for k, v in val_by_ds.items()))
        if pres_val is not None:
            logger.info(f"        presence: train={train_comp['pres']:.4f}  val heat={val_heat:.4f}  "
                        + "  ".join(f"{k}={v:.4f}" for k, v in pres_val.items()))

        # 毎エポックのチェックポイント (後から PA などで最良エポックを選べるように)
        sv_keys  = [name for name, p in sv.named_parameters() if p.requires_grad]
        sv_state = {k: v.cpu() for k, v in sv.state_dict().items() if k in sv_keys}
        ckpt_dir = out_dir / "epochs"
        ckpt_dir.mkdir(exist_ok=True)
        torch.save(
            {"epoch": epoch, "sv_state": sv_state, "val_loss": val_loss,
             "val_loss_by_dataset": val_by_ds, "args": vars(args)},
            ckpt_dir / f"epoch_{epoch:03d}.pth",
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path     = out_dir / "best_model.pth"
            torch.save(
                {
                    "epoch":    epoch,
                    "sv_state": sv_state,
                    "val_loss": best_val_loss,
                    "args":     vars(args),
                },
                ckpt_path,
            )
            logger.info(f"  -> best checkpoint 保存: {ckpt_path}  (val_loss={best_val_loss:.4f})")

        # 再開用のフル状態 (毎エポック上書き)。--resume <out>/last.pth で続きから回せる
        torch.save(
            {"epoch": epoch, "sv_state": sv_state, "val_loss": val_loss,
             "best_val_loss": best_val_loss,
             "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(),
             "scaler":    scaler.state_dict() if scaler is not None else None,
             "args": vars(args)},
            out_dir / "last.pth.tmp",
        )
        os.replace(out_dir / "last.pth.tmp", out_dir / "last.pth")

        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        if probes and args.vis_every > 0 and epoch % args.vis_every == 0:
            run_visualization(sv, sv_teacher, probes, epoch, out_dir, DEVICE, logger, teacher_mode=args.teacher)

    # 毎エポックのチェックポイント (epochs/) と再開用 last.pth は学習完了後に削除 (中断時のみ残る)
    shutil.rmtree(out_dir / "epochs", ignore_errors=True)
    (out_dir / "last.pth").unlink(missing_ok=True)

    logger.info(f"学習完了。best val_loss={best_val_loss:.4f}")
    logger.info(f"チェックポイント: {out_dir / 'best_model.pth'}")



if __name__ == "__main__":
    main()
