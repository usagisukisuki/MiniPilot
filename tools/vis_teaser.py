"""
vis_teaser.py - README 冒頭の図: 同じ画像に text / visual prompt / audio prompt で指示したときのヒートマップを並べる

対象は COCO val2017 の 1 カテゴリ (既定 airplane) の target。参照 (visual) と音声クリップ (audio) は評価と同じ固定の組
(visual: VP キャッシュの seed 0 の参照の 112px 切り出し、audio: FSD50K eval クリップ)。
候補のうち 3 つとも argmax が GT bbox に入り、3 つの AHP の最小値が大きいものを選ぶ (--pick で順位を指定)。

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
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
import precompute_audio as PA  # noqa: E402
from model import AudioPromptPilot  # noqa: E402
from train_ap import APCache, APDataset  # noqa: E402
from train_vp import DEVICE, VPCache, VPDataset, build_model, patch_masks  # noqa: E402


def heat_overlay(ax, img: Image.Image, heat: np.ndarray, grid: int):
    W, H = img.size
    ax.imshow(img)
    h = torch.from_numpy(heat).view(1, 1, grid, grid)
    h = F.interpolate(h, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
    ax.imshow(h / max(h.max(), 1e-8), cmap="jet", alpha=0.5, extent=(0, W, H, 0))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vp-ckpt", default="./result/ckpts_vp_mix_crop112/best_model.pth")
    p.add_argument("--ap-ckpt", default="./result/ckpts_ap_mn10_crop/best_model.pth")
    p.add_argument("--vp-cache", default="/data2/kato/dataset/vp_cache_coco")
    p.add_argument("--ap-cache", default="/data2/kato/dataset/ap_cache_fsd50k")
    p.add_argument("--img-cache", default="/data2/kato/dataset/img_cache_224")
    p.add_argument("--category", default="airplane")
    p.add_argument("--pick", type=int, default=0, help="候補の順位 (0 = AHP の最小値が一番大きいもの)")
    p.add_argument("--out", default="./assets/heatmap_examples.png")
    p.add_argument("--list", type=int, default=0, help="上位 N 件の候補を表示するだけ")
    args = p.parse_args()

    D.set_image_cache(args.img_cache)
    vck = torch.load(args.vp_ckpt, map_location=DEVICE, weights_only=True)
    va = SimpleNamespace(**vck["args"])
    vp = build_model(va)
    vp.load_state_dict(vck["vp_state"], strict=False)
    vp.eval()
    base = vp.base
    ack = torch.load(args.ap_ckpt, map_location=DEVICE, weights_only=True)
    ac = APCache(args.ap_cache)
    ap = AudioPromptPilot(base, d_audio=ac.meta["d_tok"], n_null=ack["args"]["n_null"]).to(DEVICE)
    ap.load_state_dict(ack["ap_state"], strict=False)
    ap.eval()

    vc = VPCache(args.vp_cache, "val")
    vds = VPDataset(vc, fixed_ref=True, seed=0, ref_mode=va.ref_mode, ref_size=va.ref_size)
    ads = APDataset(ac, "val", "eval", seed=0)
    k = ac.names.index(args.category)
    src0 = list(ac.meta["sources"]).index("coco")
    rows = [r for r in np.flatnonzero((ads.cat == k) & (ads.src == src0))]
    over, cent = patch_masks(vc.boxes, vc.box_off, vc.grid)
    g = vc.grid

    cands = []
    with torch.no_grad():
        for r in rows:
            ti = int(ads.idx[r])
            img, ref, box, _, _ = vds[ti]
            _, tok, n, _, _ = ads[r]
            img = img[None].to(DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feats = base(img, [args.category])
                lt = base.lin_seg_head(feats[:, base.vision_model.trunk.num_prefix_tokens:]).squeeze(-1)
                lv = vp(img, ref[None].to(DEVICE), box[None].to(DEVICE))
                la = ap(img, tok[None].to(DEVICE), torch.tensor([n], device=DEVICE))
            hs = [x.float().softmax(-1)[0].cpu().numpy() for x in (lt, lv, la)]
            hit = all(cent[ti][h.argmax()] for h in hs)
            ahp = [float((h * over[ti]).sum()) for h in hs]
            area = float(sum((b[2] - b[0]) * (b[3] - b[1]) for b in vc.boxes[vc.box_off[ti]:vc.box_off[ti + 1]]))
            if hit and 0.05 <= area <= 0.5:
                cands.append((min(ahp), ti, r, hs, ahp))
    cands.sort(key=lambda c: -c[0])
    print(f"{args.category}: {len(rows)} targets, {len(cands)} candidates (all hit, bbox area 5–50%)")
    if args.list:
        for s, ti, r, _, ahp in cands[:args.list]:
            print(f"  ti={ti}  min AHP={s:.3f}  text/visual/audio AHP={ahp[0]:.3f}/{ahp[1]:.3f}/{ahp[2]:.3f}  {vc.paths[ti]}")
        return

    _, ti, r, hs, ahp = cands[args.pick]
    tgt = Image.open(vc.paths[ti]).convert("RGB")
    j = vds.ref_index(ti)
    ref_img = Image.open(os.path.join(vds.crop_dir, str(j // 1000), f"{j}.jpg")).convert("RGB")
    clip = json.load(open(os.path.join(args.ap_cache, "clips.json")))[int(ads.fixed_clip[r])]
    wav = PA._load_wav(os.path.join(PA.FSD_ROOT, "FSD50K.eval_audio", clip["fname"] + ".wav"))
    spec = PA.MelEval(DEVICE)(torch.from_numpy(wav)[None].to(DEVICE))[0].cpu().numpy()

    W, H = tgt.size
    col_w = 12 * 0.98 / (3 + 2 * 0.03)                       # 1 列の幅 (inch)
    fig_h = col_w * (0.42 + H / W) * (1 + 0.04 / 2) / 0.92
    fig, axes = plt.subplots(2, 3, figsize=(12, fig_h),
                             gridspec_kw={"height_ratios": [0.42, H / W], "hspace": 0.04, "wspace": 0.03})
    titles = [f'Text: "{args.category}"', "Visual prompt", "Audio prompt"]
    for c in range(3):
        top = axes[0, c]
        top.axis("off")
        if c == 0:
            top.text(0.5, 0.5, f'"{args.category}"', ha="center", va="center", fontsize=26,
                     family="DejaVu Sans Mono", transform=top.transAxes)
        elif c == 1:
            top.imshow(ref_img, extent=(0, 1, 0, 1))
            top.set_xlim(-0.6, 1.6)
            top.set_ylim(0, 1)
            top.set_aspect("equal")
        else:
            top.imshow(spec, origin="lower", cmap="magma", extent=(0, 1, 0, 0.42), aspect="auto")
            top.set_xlim(0, 1)
            top.set_ylim(0, 0.42)
        top.set_title(titles[c], fontsize=17, fontweight="bold", pad=6)
        heat_overlay(axes[1, c], tgt, hs[c], g)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"saved {args.out}  ti={ti}  {vc.paths[ti]}  clip={clip['fname']}  "
          f"AHP text/visual/audio={ahp[0]:.3f}/{ahp[1]:.3f}/{ahp[2]:.3f}")


if __name__ == "__main__":
    main()
