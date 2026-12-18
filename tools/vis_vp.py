"""
vis_vp.py - visual prompt 版 MiniPilot のヒートマップを val2017 のサンプルで可視化する

各行: 参照画像 (bbox = プロンプト) | 対象画像 + visual prompt のヒートマップ | 対象画像 + テキスト (カテゴリ名) のヒートマップ
対象画像の緑枠 = そのカテゴリの GT bbox、× = ヒートマップの argmax (緑 = 当たり、赤 = 外れ)。

使い方:
  bash tools/run_gpu0.sh tools/vis_vp.py --ckpt result/ckpts_vp_mix_crop112_presence/best_model.pth --out analysis/vp
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from train_vp import DEVICE, VPCache, VPDataset, build_model  # noqa: E402


def overlay(ax, img: Image.Image, heat: np.ndarray, boxes, title: str, hit: bool, grid: int):
    W, H = img.size
    ax.imshow(img)
    h = torch.from_numpy(heat).view(1, 1, grid, grid)
    h = F.interpolate(h, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
    ax.imshow(h / max(h.max(), 1e-8), cmap="jet", alpha=0.45, extent=(0, W, H, 0))
    for x1, y1, x2, y2 in boxes:
        ax.add_patch(plt.Rectangle((x1 * W, y1 * H), (x2 - x1) * W, (y2 - y1) * H,
                                   fill=False, ec="lime", lw=1.6))
    am = int(heat.argmax())
    ax.plot((am % grid + 0.5) / grid * W, (am // grid + 0.5) / grid * H, "x",
            color="lime" if hit else "red", ms=14, mew=3.5)
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="./result/ckpts_vp_mix_crop112_presence/best_model.pth")
    p.add_argument("--vp-cache", default="/data2/kato/dataset/vp_cache_coco")
    p.add_argument("--img-cache", default="/data2/kato/dataset/img_cache_224")
    p.add_argument("--out", default="./analysis/vp")
    p.add_argument("--n", type=int, default=24, help="サンプル数 (1 枚に --per-fig 行ずつ)")
    p.add_argument("--per-fig", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ck = torch.load(args.ckpt, map_location=DEVICE, weights_only=True)
    a = SimpleNamespace(**ck["args"])
    model = build_model(a)
    model.load_state_dict(ck["vp_state"], strict=False)
    model.eval()
    base = model.base

    D.set_image_cache(args.img_cache)
    c = VPCache(args.vp_cache, "val")
    ds = VPDataset(c, fixed_ref=True, seed=0, ref_mode=getattr(a, "ref_mode", "full"),
                   ref_size=getattr(a, "ref_size", 224))          # 評価と同じ参照
    grid = c.grid
    idx = random.Random(args.seed).sample(range(len(ds)), args.n)

    rows = []
    with torch.no_grad():
        for i in idx:
            img, ref, box, _, _ = ds[i]
            img, ref, box = img[None].to(DEVICE), ref[None].to(DEVICE), box[None].to(DEVICE)
            hv = model(img, ref, box).float().softmax(-1)[0].cpu().numpy()
            name = c.cat_names[int(c.t_cat[i])]
            feats = base(img, [name])
            logits = base.lin_seg_head(feats[:, base.vision_model.trunk.num_prefix_tokens:]).squeeze(-1)
            ht = logits.float().softmax(-1)[0].cpu().numpy()
            rows.append((i, ds.ref_index(i), name, box[0].cpu().numpy(), hv, ht))

    t = np.arange(grid)
    pc = (t + 0.5) / grid

    def hit(i, heat):
        am = int(heat.argmax())
        cx, cy = pc[am % grid], pc[am // grid]
        return any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in c.boxes[c.box_off[i]:c.box_off[i + 1]])

    os.makedirs(args.out, exist_ok=True)
    for f in range(0, len(rows), args.per_fig):
        chunk = rows[f:f + args.per_fig]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(13, 3.6 * len(chunk)))
        for r, (i, j, name, box, hv, ht) in enumerate(chunk):
            ax = axes[r]
            ref_img = Image.open(c.img_path[int(c.ref_img[j])]).convert("RGB")
            W, H = ref_img.size
            ax[0].imshow(ref_img)
            x1, y1, x2, y2 = c.ref_bbox[j]                  # 元画像のピクセル (crop モードでも全体に描く)
            ax[0].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                          fill=False, ec="yellow", lw=2.5))
            ax[0].set_title(f"reference (prompt): {name}", fontsize=11)
            ax[0].axis("off")
            tgt = Image.open(c.paths[i]).convert("RGB")
            boxes = c.boxes[c.box_off[i]:c.box_off[i + 1]]
            overlay(ax[1], tgt, hv, boxes, "visual prompt", hit(i, hv), grid)
            overlay(ax[2], tgt, ht, boxes, f'text: "{name}"', hit(i, ht), grid)
        fig.tight_layout()
        path = os.path.join(args.out, f"sample_{f // args.per_fig:02d}.png")
        fig.savefig(path, dpi=80)
        plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    main()
