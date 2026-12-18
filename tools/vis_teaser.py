"""
vis_teaser.py - README 冒頭の図: 1 組のプロンプト (既定 airplane) を、その物体が写っている画像と写っていない画像に入れる

列 (横並び) = DINOv3 attention (プロンプトなし: 凍結 DINOv3 の最終ブロックで CLS が各パッチに向ける attention の
ヘッド平均) | text (カテゴリ名) | visual prompt (参照の 112px 切り出し) | audio prompt (FSD50K eval クリップ)。
上段に各列のプロンプト、その下に 4 枚の画像 (COCO val2017) を 2×2 で並べる。4 枚すべてに同じプロンプトを使う。

プロンプト: 参照と音声クリップは、そのカテゴリの val target のうち評価の固定の組で一番よく当たるもの
(text / visual / audio の argmax がすべて GT bbox に入り、3 つの AHP の最小値が最大) に固定していた組。
画像: --images (VP キャッシュ vp_cache_coco/val の target 番号)。既定は飛行機あり 2 枚 (飛行機だけ / 手前にジープとバイク、奥に飛行機)、
飛行機なし 2 枚 (列車 / 猫)。
色: DINOv3 は画像ごとに最大値で正規化。プロンプトの 3 列は全パネル共通のスケール (上限 = 3 列の全パネルの最大値)。
  --scale presence (既定): (z - 画像の中央値)+ × σ(s)。presence を学習した MiniPilot は写っている画像でロジット全体が
    底上げされるので、底上げ分を引いて形を見せ、強さは写っている確率 σ(s) で決める (写っていない画像はほぼ消える)
  --scale logit: ロジットそのもの (0 以下 = 色なし)
画像は 4:3 に中央で切り出す。

使い方:
  bash tools/run_gpu0.sh tools/vis_teaser.py --out assets/heatmap_examples.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["font.family"] = "Noto Sans"  # README の図はすべて Noto Sans (等幅は Noto Sans Mono)
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
import precompute_audio as PA  # noqa: E402
from model import AudioPromptPilot, presence_score, sa_cls_dist  # noqa: E402
from train_ap import APCache, APDataset  # noqa: E402
from train_vp import DEVICE, VPCache, VPDataset, build_model, patch_masks  # noqa: E402

ASPECT = 4 / 3   # 画像の幅 / 高さ
PROMPT_H = 0.36  # 上段 (プロンプト) の高さ / 1 列 (2 パネル) の幅


def crop_box(W: int, H: int) -> tuple[int, int, int, int]:
    """画像を ASPECT に中央で切り出す (x0, y0, x1, y1)。"""
    if W / H > ASPECT:
        w = round(H * ASPECT)
        x0 = (W - w) // 2
        return x0, 0, x0 + w, H
    h = round(W / ASPECT)
    y0 = (H - h) // 2
    return 0, y0, W, y0 + h


def heat_overlay(ax, img: Image.Image, heat: np.ndarray, grid: int, vmax: float | None):
    """vmax = None なら画像ごとに最大値で正規化、数値なら 0〜vmax の絶対スケール。"""
    W, H = img.size
    h = torch.from_numpy(heat).view(1, 1, grid, grid).float()
    h = F.interpolate(h, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
    x0, y0, x1, y1 = crop_box(W, H)
    h = h[y0:y1, x0:x1]
    ax.imshow(img.crop((x0, y0, x1, y1)))
    v = h / max(h.max(), 1e-8) if vmax is None else np.clip(h / vmax, 0, 1)
    ax.imshow(v, cmap="jet", vmin=0, vmax=1, alpha=0.5, extent=(0, x1 - x0, y1 - y0, 0))
    ax.set_xlim(0, x1 - x0)
    ax.set_ylim(y1 - y0, 0)
    ax.axis("off")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vp-ckpt", default="./result/ckpts_vp_mix_crop112_presence/best_model.pth")
    p.add_argument("--ap-ckpt", default="./result/ckpts_ap_mn10_crop_presence/best_model.pth")
    p.add_argument("--vp-cache", default="/data2/kato/dataset/vp_cache_coco")
    p.add_argument("--ap-cache", default="/data2/kato/dataset/ap_cache_fsd50k")
    p.add_argument("--img-cache", default="/data2/kato/dataset/img_cache_224")
    p.add_argument("--category", default="airplane", help="プロンプトのカテゴリ (4 枚すべてに使う)")
    p.add_argument("--images", default="2943,2395,9538,3484",
                   help="2×2 に並べる画像 (vp_cache_coco/val の target 番号、カンマ区切り 4 つ)")
    p.add_argument("--scale", default="presence", choices=["logit", "presence"],
                   help="プロンプトの 3 列の色。logit = ロジットそのもの (0 以下は色なし)。presence = (z - 画像の中央値)+ "
                        "× σ(s) (s = presence スコア)。presence を学習したモデルは写っている画像でロジット全体が底上げされ、"
                        "logit では背景まで色が付くので、底上げ分を引いて形を見せ、強さは写っている確率で決める")
    p.add_argument("--out", default="./assets/heatmap_examples.png")
    args = p.parse_args()
    images = [int(x) for x in args.images.split(",")]

    D.set_image_cache(args.img_cache)
    vck = torch.load(args.vp_ckpt, map_location=DEVICE, weights_only=True)
    va = SimpleNamespace(**vck["args"])
    vp = build_model(va)
    vp.load_state_dict(vck["vp_state"], strict=False)
    vp.eval()
    base = vp.base
    vm = base.vision_model
    npt = vm.trunk.num_prefix_tokens
    ack = torch.load(args.ap_ckpt, map_location=DEVICE, weights_only=True)
    ac = APCache(args.ap_cache)
    ap = AudioPromptPilot(base, d_audio=ac.meta["d_tok"], n_null=ack["args"]["n_null"]).to(DEVICE)
    ap.load_state_dict(ack["ap_state"], strict=False)
    ap.eval()

    vc = VPCache(args.vp_cache, "val")
    vds = VPDataset(vc, fixed_ref=True, seed=0, ref_mode=va.ref_mode, ref_size=va.ref_size)
    ads = APDataset(ac, "val", "eval", seed=0)
    src0 = list(ac.meta["sources"]).index("coco")
    over, cent = patch_masks(vc.boxes, vc.box_off, vc.grid)
    g = vc.grid
    clips = json.load(open(os.path.join(args.ap_cache, "clips.json")))
    name = args.category

    def run(ti: int, ref, box, tok, n):
        img = vds[ti][0][None].to(DEVICE)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, sa, _ = vm(img, None, return_attn=True, gcas=nn.ModuleDict())
            feats = base(img, [name])
            lt = base.lin_seg_head(feats[:, npt:]).squeeze(-1)
            lv = vp(img, ref[None].to(DEVICE), box[None].to(DEVICE))
            la = ap(img, tok[None].to(DEVICE), torch.tensor([n], device=DEVICE))
        hd = sa_cls_dist(sa[-1], npt)[0].float().cpu().numpy()
        run.logits = [x.float()[0].cpu().numpy() for x in (lt, lv, la)]
        return [hd] + [x.float().softmax(-1)[0].cpu().numpy() for x in (lt, lv, la)]

    # プロンプト: 評価の固定の組で一番よく当たる target の参照とクリップ
    best = None
    for r in np.flatnonzero((ads.cat == ac.names.index(name)) & (ads.src == src0)):
        ti = int(ads.idx[r])
        _, ref, box, _, _ = vds[ti]
        _, tok, n, _, _ = ads[r]
        hs = run(ti, ref, box, tok, n)[1:]
        if not all(cent[ti][h.argmax()] for h in hs):
            continue
        bx = vc.boxes[vc.box_off[ti]:vc.box_off[ti + 1]]
        if not 0.05 <= float(sum((b[2] - b[0]) * (b[3] - b[1]) for b in bx)) <= 0.5:
            continue
        s = min(float((h * over[ti]).sum()) for h in hs)
        if best is None or s > best[0]:
            best = (s, ti, int(r), ref, box, tok, n)
    _, ti0, r0, ref, box, tok, n = best
    j = vds.ref_index(ti0)
    clip = clips[int(ads.fixed_clip[r0])]
    print(f"prompt: reference {j} (from target {ti0})  clip {clip['fname']}", flush=True)

    heats, logits = [], []
    for ti in images:
        heats.append(run(ti, ref, box, tok, n))
        logits.append(run.logits)
    # プロンプトの 3 列はロジット (または底上げを引いて σ(s) を掛けたもの) で色付けし、全パネル共通のスケールにする。
    # softmax だと物体がない画像でも合計 1 なのでどこかに山ができてしまう
    for h, lg in zip(heats, logits):
        if args.scale == "logit":
            h[1:] = lg
        else:
            h[1:] = [np.clip(z - np.median(z), 0, None)
                     * float(torch.sigmoid(presence_score(torch.from_numpy(z)[None], base.presence_topk))[0]) for z in lg]
    vmax = max(float(h[c].max()) for h in heats for c in (1, 2, 3))
    for ti, lg in zip(images, logits):
        print(f"  ti={ti} ({vc.cat_names[int(vc.t_cat[ti])]})  logit max="
              f"{lg[0].max():.2f}/{lg[1].max():.2f}/{lg[2].max():.2f}  logit mean="
              f"{lg[0].mean():.2f}/{lg[1].mean():.2f}/{lg[2].mean():.2f}", flush=True)

    ref_img = Image.open(os.path.join(vds.crop_dir, str(j // 1000), f"{j}.jpg")).convert("RGB")
    wav = PA._load_wav(os.path.join(PA.FSD_ROOT, "FSD50K.eval_audio", clip["fname"] + ".wav"))
    spec = PA.MelEval(DEVICE)(torch.from_numpy(wav)[None].to(DEVICE))[0].cpu().numpy()

    # 4 列 (プロンプトの種類) × [プロンプト / 画像 2×2]。2×2 の画像部分の高さ = 列の幅 / ASPECT
    col_w = 3.6
    fig_h = col_w * (PROMPT_H + 1 / ASPECT) * 1.04 + 0.45
    fig = plt.figure(figsize=(4 * col_w + 0.5, fig_h))
    outer = GridSpec(2, 4, figure=fig, height_ratios=[PROMPT_H, 1 / ASPECT], left=0.004, right=0.996,
                     top=1 - 0.42 / fig_h, bottom=0.004, wspace=0.04, hspace=0.04)
    titles = ["DINOv3 attention", "Text", "Visual prompt", "Audio prompt"]
    for c in range(4):
        top = fig.add_subplot(outer[0, c])
        top.axis("off")
        if c == 0:
            top.text(0.5, PROMPT_H / 2, "(no prompt)", ha="center", va="center", fontsize=15,
                     color="0.45", style="italic")
        elif c == 1:
            top.text(0.5, PROMPT_H / 2, f'"{name}"', ha="center", va="center", fontsize=22,
                     family="Noto Sans Mono")
        elif c == 2:
            rw, rh = ref_img.size
            h = PROMPT_H * 0.96
            w = h * rw / rh
            top.imshow(ref_img, extent=(0.5 - w / 2, 0.5 + w / 2, (PROMPT_H - h) / 2, (PROMPT_H + h) / 2))
        else:
            top.imshow(spec, origin="lower", cmap="magma", extent=(0.04, 0.96, 0.01, PROMPT_H - 0.01))
        top.set_aspect("auto")
        top.set_xlim(0, 1)
        top.set_ylim(0, PROMPT_H)
        top.set_title(titles[c], fontsize=17, fontweight="bold", pad=6)
        inner = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1, c], hspace=0.03, wspace=0.03)
        for e, (ti, h) in enumerate(zip(images, heats)):
            heat_overlay(fig.add_subplot(inner[e // 2, e % 2]), Image.open(vc.paths[ti]).convert("RGB"),
                         h[c], g, None if c == 0 else vmax)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=130)
    plt.close(fig)
    print(f"saved {args.out}  vmax={vmax:.3f}")


if __name__ == "__main__":
    main()
