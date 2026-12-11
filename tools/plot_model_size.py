"""plot_model_size.py - README の比較図 (assets/model_size_comparison.png) を作る

MiniPilot と SteerViT のパラメータ数・FLOPs・9 セット平均 PA を縦棒で並べる。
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

BG, INK, BASE = "#FCFCFA", "#0B0B0B", "#D6D5D0"
GRAY, ACCENT, ACCENT_DARK = "#CAC9C4", "#15B8A6", "#0F766E"


def bar(ax, x, h, color, width, ymax):
    """上側だけ角を丸めた棒 (下端は基線に揃える)。"""
    r  = min(0.025 * ymax, h / 2)
    rx = 0.07
    ax.add_patch(FancyBboxPatch((x - width / 2, 0), width, h, boxstyle=f"round,pad=0,rounding_size={rx}",
                                mutation_aspect=r / rx, fc=color, ec="none"))
    ax.add_patch(Rectangle((x - width / 2, 0), width, h - r, fc=color, ec="none"))


def badge(ax, x, y, text):
    """MiniPilot の棒の上に出す倍率のラベル (塗りつぶしのピル)。"""
    ax.text(x, y, text, ha="center", va="bottom", fontsize=17, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.9", fc=ACCENT_DARK, ec="none"))


def panel(ax, title, vals, fmt, note, ymax=None):
    ymax = ymax or max(vals) * 1.13
    w = 0.56
    for i, (v, c) in enumerate(zip(vals, (GRAY, ACCENT))):
        bar(ax, i, v, c, w, ymax)
        ax.text(i, v + ymax * 0.025, fmt(v), ha="center", va="bottom", fontsize=26, fontweight="bold", color=INK)
    badge(ax, 1, vals[1] + ymax * 0.135, note)
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(0, ymax)
    ax.set_xticks([0, 1], ["SteerViT", "MiniPilot"], fontsize=22, fontweight="bold", color=INK)
    ax.get_xticklabels()[1].set_color(ACCENT_DARK)
    ax.tick_params(axis="x", length=0, pad=14)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.set_facecolor(BG)
    ax.set_title(title, loc="left", fontsize=22, fontweight="bold", color=INK, pad=22)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                 "assets", "model_size_comparison.png"))
    args = p.parse_args()

    pa = (sum(PA_STEERVIT) / len(PA_STEERVIT), sum(PA_MINIPILOT) / len(PA_MINIPILOT))
    fig, axs = plt.subplots(1, 3, figsize=(20, 7.0), facecolor=BG)
    panel(axs[0], "Parameters", PARAMS_M, lambda v: f"{v:.1f}M",
          f"{PARAMS_M[0] / PARAMS_M[1]:.1f}× smaller")
    panel(axs[1], "FLOPs / image", FLOPS_G, lambda v: f"{v:.1f}G",
          f"{FLOPS_G[0] / FLOPS_G[1]:.1f}× fewer")
    panel(axs[2], "Pointing accuracy (9-set mean)", pa, lambda v: f"{v:.1f}%",
          f"{pa[1] - pa[0]:+.1f}pt", ymax=max(pa) * 1.27)
    fig.suptitle("MiniPilot vs. SteerViT", x=0.035, y=0.975, ha="left", fontsize=34, fontweight="bold", color=INK)
    fig.subplots_adjust(left=0.035, right=0.985, top=0.80, bottom=0.11, wspace=0.10)
    fig.savefig(args.out, dpi=100, facecolor=BG)
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
