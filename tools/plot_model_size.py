"""plot_model_size.py - README の比較図 (assets/model_size_comparison.png) を作る

MiniPilot と SteerViT のパラメータ数・FLOPs・9 セット平均 PA を並べる。
値は README の表 (test.py が出すパラメータ / FLOPs、test.sh の PA) から手で写す。

使い方: python tools/plot_model_size.py [--out assets/model_size_comparison.png]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

# (SteerViT, MiniPilot)
PARAMS_M = (464.4, 49.9)       # 全パラメータ (M)
FLOPS_G  = (135.76, 10.74)     # B=1、SteerViT 336px / MiniPilot 224px
# 9 セット (RefCOCO val/testA/testB, RefCOCO+ val/testA/testB, RefCOCOg val, VG val, GQA val) の PA
PA_STEERVIT  = (87.9, 89.6, 85.3, 80.4, 86.3, 74.3, 84.2, 71.1, 53.0)
PA_MINIPILOT = (90.501, 92.101, 88.950, 80.315, 86.076, 74.249, 85.154, 72.928, 58.667)

BG, INK, MUTED, BASE = "#FCFCFA", "#0B0B0B", "#55554F", "#D6D5D0"
GRAY, ACCENT = "#CAC9C4", "#15B8A6"


def bar(ax, x, h, color, width=0.5, radius_frac=0.02, ymax=1.0):
    """上側だけ角を丸めた棒 (下端は基線に揃える)。
    角丸の箱を描き、下側の角丸を高さ h - r の長方形で覆う (r = 縦方向の角の半径)。"""
    r  = min(radius_frac * ymax, h / 2)
    rx = 0.06   # 横方向の角の半径 (x のデータ単位)
    ax.add_patch(FancyBboxPatch((x - width / 2, 0), width, h, boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=r / rx, fc=color, ec="none"))
    ax.add_patch(Rectangle((x - width / 2, 0), width, h - r, fc=color, ec="none"))


def panel(ax, title, vals, fmt, note):
    ymax = max(vals) * 1.25
    for i, (v, c) in enumerate(zip(vals, (GRAY, ACCENT))):
        bar(ax, i, v, c, ymax=ymax)
        ax.text(i, v + ymax * 0.03, fmt(v), ha="center", va="bottom", fontsize=26, fontweight="bold", color=INK)
    ax.text(1, vals[1] + ymax * 0.135, note, ha="center", va="bottom", fontsize=18, color=INK)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, ymax)
    ax.set_xticks([0, 1], ["SteerViT", "MiniPilot"], fontsize=22, fontweight="bold", color=INK)
    ax.tick_params(axis="x", length=0, pad=14)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.set_facecolor(BG)
    ax.set_title(title, loc="left", fontsize=22, fontweight="bold", color=INK, pad=24)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                 "assets", "model_size_comparison.png"))
    args = p.parse_args()

    pa = (sum(PA_STEERVIT) / len(PA_STEERVIT), sum(PA_MINIPILOT) / len(PA_MINIPILOT))
    fig, axs = plt.subplots(1, 3, figsize=(20, 9.2), facecolor=BG)
    panel(axs[0], "Parameters", PARAMS_M, lambda v: f"{v:.1f}M",
          f"{PARAMS_M[0] / PARAMS_M[1]:.1f}× smaller")
    panel(axs[1], "FLOPs / image", FLOPS_G, lambda v: f"{v:.1f}G",
          f"{FLOPS_G[0] / FLOPS_G[1]:.1f}× fewer")
    panel(axs[2], "Pointing accuracy (mean of 9 sets)", pa, lambda v: f"{v:.1f}%",
          f"{pa[1] - pa[0]:+.1f}pt")
    fig.suptitle("MiniPilot vs. SteerViT", x=0.035, y=0.985, ha="left", fontsize=34, fontweight="bold", color=INK)
    fig.text(0.035, 0.012,
             "FLOPs at batch 1: SteerViT 336px input, MiniPilot 224px. Pointing accuracy: RefCOCO val/testA/testB, "
             "RefCOCO+ val/testA/testB, RefCOCOg val, VG val, GQA val (test.py).",
             ha="left", va="bottom", fontsize=13, color=MUTED)
    fig.subplots_adjust(left=0.035, right=0.985, top=0.80, bottom=0.14, wspace=0.12)
    fig.savefig(args.out, dpi=100, facecolor=BG)
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
