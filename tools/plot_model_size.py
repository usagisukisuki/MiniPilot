"""plot_model_size.py - README の比較図 (assets/model_size_comparison.png) を作る

MiniPilot と SteerViT のパラメータ数・FLOPs・9 セット平均 PA を 3 枚のカードで並べる。
値は README の表 (test.py が出すパラメータ / FLOPs、test.sh の PA) から手で写す。

使い方: python tools/plot_model_size.py [--out assets/model_size_comparison.png]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

# (SteerViT, MiniPilot)
PARAMS_M = (464.4, 49.9)       # 全パラメータ (M)
FLOPS_G  = (135.76, 10.74)     # B=1、SteerViT 336px / MiniPilot 224px
# 9 セット (RefCOCO val/testA/testB, RefCOCO+ val/testA/testB, RefCOCOg val, VG val, GQA val) の PA
PA_STEERVIT  = (87.9, 89.6, 85.3, 80.4, 86.3, 74.3, 84.2, 71.1, 53.0)
PA_MINIPILOT = (90.501, 92.101, 88.950, 80.315, 86.076, 74.249, 85.154, 72.928, 58.667)

BG, CARD, INK, LABEL = "#0B1220", "#141D2F", "#F1F5F9", "#8A96A8"
GRAY, ACCENT = "#3A4558", "#2DD4BF"
W, H = 2000, 720          # 図のサイズ (px)。軸はピクセル座標で描く


def text_width(ax, t) -> float:
    r = ax.figure.canvas.get_renderer()
    bb = t.get_window_extent(renderer=r)
    return bb.width


def rounded(ax, x, y, w, h, r, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=color, ec="none"))


def card(ax, x0, y0, cw, ch, label, hero, hero_sub, vals, fmt, vmax):
    rounded(ax, x0, y0, cw, ch, 28, CARD)
    pad = 44
    top = y0 + ch
    ax.text(x0 + pad, top - 62, label, fontsize=17, fontweight="bold", color=LABEL, va="baseline")

    ax.text(x0 + pad, top - 172, hero, fontsize=72, fontweight="bold", color=ACCENT, va="baseline")
    ax.text(x0 + pad + 4, top - 222, hero_sub, fontsize=22, color=INK, va="baseline")

    # 行ごとに「名前 ……… 値」、その下に全幅のバー
    bar_w, bar_h = cw - 2 * pad, 22
    for i, (name, v, c) in enumerate(zip(("SteerViT", "MiniPilot"), vals, (GRAY, ACCENT))):
        yt = top - 304 - i * 100
        bold = "bold" if i else "normal"
        ax.text(x0 + pad, yt, name, fontsize=20, fontweight=bold, color=INK, va="baseline")
        ax.text(x0 + cw - pad, yt, fmt(v), fontsize=20, fontweight=bold, color=INK, va="baseline", ha="right")
        rounded(ax, x0 + pad, yt - 48, bar_w, bar_h, bar_h / 2, "#1C2740")          # トラック
        rounded(ax, x0 + pad, yt - 48, max(bar_w * v / vmax, bar_h), bar_h, bar_h / 2, c)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                 "assets", "model_size_comparison.png"))
    args = p.parse_args()

    pa = (sum(PA_STEERVIT) / len(PA_STEERVIT), sum(PA_MINIPILOT) / len(PA_MINIPILOT))
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(60, H - 88, "MiniPilot", fontsize=44, fontweight="bold", color=ACCENT, va="baseline")
    t = ax.text(60, H - 88, "MiniPilot", fontsize=44, fontweight="bold", color="none", va="baseline")
    ax.text(60 + text_width(ax, t) + 18, H - 88, "vs. SteerViT", fontsize=44, fontweight="bold",
            color=INK, va="baseline")

    gap, x0, y0, ch = 32, 60, 50, 500
    cw = (W - 2 * x0 - 2 * gap) / 3
    card(ax, x0, y0, cw, ch, "PARAMETERS",
         f"{PARAMS_M[0] / PARAMS_M[1]:.1f}×", "fewer parameters", PARAMS_M, lambda v: f"{v:.1f}M", max(PARAMS_M))
    card(ax, x0 + (cw + gap), y0, cw, ch, "COMPUTE PER IMAGE",
         f"{FLOPS_G[0] / FLOPS_G[1]:.1f}×", "fewer FLOPs", FLOPS_G, lambda v: f"{v:.1f} GFLOPs", max(FLOPS_G))
    card(ax, x0 + 2 * (cw + gap), y0, cw, ch, "POINTING ACCURACY",
         f"{pa[1] - pa[0]:+.1f}pt", "higher mean over 9 benchmarks", pa, lambda v: f"{v:.1f}%", 100.0)

    fig.savefig(args.out, dpi=100, facecolor=BG)
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
