"""
vis_presence.py - presence の可視化: 同じ画像に「写っている名前 / 写っていない名前 / 写っていない表現」を入れたヒートマップを、
オリジナルの SteerViT、presence なし (base)、presence あり で並べる

行 = 画像 (presence val = COCO val2017 の固定の組、学習に使っていない)
列 = モデルごとに [ポジ名 | ネガ名 | ネガ表現]  (--ckpts / --names、"steervit" = オリジナルの SteerViT)
色: パッチの softmax をパネルごとに最大値で正規化 (どこを指すか)。重ねる濃さ (alpha) は σ(s) に比例 (写っている確率)。
     ネガで σ(s) が小さければヒートマップがほぼ消える。
見出し: テキストと p = σ(s)。緑 = 正解 (ポジで p > 0.5 / ネガで p <= 0.5)、赤 = 不正解。

使い方:
  bash tools/run_gpu0.sh tools/vis_presence.py --out ./analysis/presence/vis_presence.png
  (--images でval の画像番号 (0 始まり、3 件ごとに 1 枚) を指定、既定は seed で 8 枚)
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import PresenceValDataset  # noqa: E402
from eval_presence import Scorer  # noqa: E402
from model import presence_score  # noqa: E402

KIND_LABEL = {(1, "name"): "pos name", (0, "name"): "neg name", (0, "expr"): "neg expr"}


def run(m: Scorer, imgs: torch.Tensor, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """→ softmax ヒートマップ (B, N), σ(s) (B,)"""
    z = m.logits(imgs, texts)
    return F.softmax(z, dim=-1).cpu().numpy(), torch.sigmoid(presence_score(z, m.topk)).cpu().numpy()


def overlay(ax, img: Image.Image, heat: np.ndarray, grid: int, p: float):
    W, H = img.size
    h = torch.from_numpy(heat).view(1, 1, grid, grid)
    h = F.interpolate(h, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
    ax.imshow(img)
    ax.imshow(h / max(h.max(), 1e-8), cmap="jet", vmin=0, vmax=1, alpha=0.65 * p)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", default=[
        "steervit",
        "./result/ckpts_minipilot_steervit_distill_gcafix_deep6_h8_mlp_mask/best_model.pth",
        "./result/ckpts_minipilot_presence/best_model.pth"], help='"steervit" = オリジナルの SteerViT')
    p.add_argument("--names", nargs="+", default=["steervit", "base", "presence"])
    p.add_argument("--steervit-ckpt", default="./pretrained_weights/steervit_dinov2_base (1).pth")
    p.add_argument("--index", default="./result/presence_index")
    p.add_argument("--images", default=None, help="val の画像番号 (カンマ区切り)")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="./analysis/presence/vis_presence.png")
    p.add_argument("--dpi", type=int, default=110)
    args = p.parse_args()

    models = [(n, Scorer(c, args.steervit_ckpt)) for n, c in zip(args.names, args.ckpts)]
    dss = {m.img_size: PresenceValDataset(args.index, full_img_size=m.img_size) for _, m in models}
    ds = next(iter(dss.values()))
    n_img = len(ds) // 3
    if args.images:
        ids = [int(x) for x in args.images.split(",")]
    else:
        ids = sorted(random.Random(args.seed).sample(range(n_img), args.n))

    rows = []   # (PIL 画像, [(text, label, kind)], {model: (heat, p)})
    for i in ids:
        items = [ds.items[3 * i + j] for j in range(3)]
        assert len({it[0] for it in items}) == 1, f"画像 {i} の 3 件が同じ画像ではない"
        texts = [it[1] for it in items]
        out = {name: run(m, torch.stack([dss[m.img_size][3 * i + j][0] for j in range(3)]), texts)
               for name, m in models}
        rows.append((Image.open(items[0][0]).convert("RGB"), items, out))

    ncol = 3 * len(models)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.6 * ncol, 2.6 * len(rows) + 0.6), squeeze=False)
    for r, (img, items, out) in enumerate(rows):
        for m, (name, model) in enumerate(models):
            heats, ps = out[name]
            for j, (_, text, label, kind) in enumerate(items):
                ax = axes[r, 3 * m + j]
                overlay(ax, img, heats[j], model.grid, float(ps[j]))
                ok = (ps[j] > 0.5) == (label == 1)
                t = textwrap.shorten(text, 46, placeholder="…")
                ax.set_title("\n".join(textwrap.wrap(t, 23)[:2]) + f"\np={ps[j]:.2f}",
                             fontsize=7.5, color="green" if ok else "red")
                if r == 0:
                    ax.text(0.5, 1.55, f"{name}: {KIND_LABEL[(label, kind)]}", transform=ax.transAxes,
                            ha="center", va="bottom", fontsize=9, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    print(f"→ {args.out}  (images={','.join(map(str, ids))})")


if __name__ == "__main__":
    main()
