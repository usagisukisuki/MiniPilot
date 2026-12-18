"""
vis_ap.py - audio prompt 版 MiniPilot のヒートマップを可視化する (val target × FSD50K eval クリップ、評価と同じ組)

各行: 音声 (メルスペクトログラム = プロンプト、FSD50K のラベル) | 対象画像 + audio prompt のヒートマップ |
      対象画像 + テキスト (カテゴリ名) のヒートマップ
対象画像の緑枠 = そのカテゴリの GT bbox、× = ヒートマップの argmax (緑 = 当たり、赤 = 外れ)。
サンプルはカテゴリごとに --per-cat 個 (person が val target の半分近くを占めるため)。

使い方:
  bash tools/run_gpu0.sh tools/vis_ap.py --ckpt result/ckpts_ap_mn10_crop_presence/best_model.pth --out analysis/ap
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import textwrap
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
import precompute_audio as PA  # noqa: E402
from model import AudioPromptPilot  # noqa: E402
from train_ap import DEVICE, APCache, APDataset  # noqa: E402
from vis_vp import overlay  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="./result/ckpts_ap_mn10_crop_presence/best_model.pth")
    p.add_argument("--ap-cache", default="/data2/kato/dataset/ap_cache_fsd50k")
    p.add_argument("--img-cache", default="/data2/kato/dataset/img_cache_224")
    p.add_argument("--out", default="./analysis/ap")
    p.add_argument("--clips", default="eval", choices=["val", "eval"])
    p.add_argument("--per-cat", type=int, default=1)
    p.add_argument("--per-fig", type=int, default=7)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from test import load_tiny
    ck = torch.load(args.ckpt, map_location=DEVICE, weights_only=True)
    c = APCache(args.ap_cache)
    base = load_tiny(ck["args"]["base_ckpt"])
    model = AudioPromptPilot(base, d_audio=c.meta["d_tok"], n_null=ck["args"]["n_null"]).to(DEVICE)
    model.load_state_dict(ck["ap_state"], strict=False)
    model.eval()

    D.set_image_cache(args.img_cache)
    ds = APDataset(c, "val", args.clips, seed=0)                      # 評価と同じ組
    rng = random.Random(args.seed)
    idx = [i for k in range(len(c.cats)) for i in rng.sample(list(ds.t_of_cat[k]), args.per_cat)]

    clips = __import__("json").load(open(os.path.join(args.ap_cache, "clips.json")))
    gt = {}
    for name in ("dev.csv", "eval.csv"):
        for r in csv.DictReader(open(os.path.join(PA.FSD_ROOT, "FSD50K.ground_truth", name))):
            gt[r["fname"]] = r["labels"].split(",")
    mel = PA.MelEval(DEVICE)

    rows = []
    with torch.no_grad():
        for i in idx:
            img, tok, n, _, _ = ds[i]
            img = img[None].to(DEVICE)
            tok, n = tok[None].to(DEVICE), torch.tensor([n], device=DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ha = model(img, tok, n).float().softmax(-1)[0].cpu().numpy()
                name = c.names[int(ds.cat[i])]
                feats = base(img, [name])
                lg = base.lin_seg_head(feats[:, base.vision_model.trunk.num_prefix_tokens:]).squeeze(-1)
            ht = lg.float().softmax(-1)[0].cpu().numpy()
            j = int(ds.fixed_clip[i])
            sub = "FSD50K.eval_audio" if clips[j]["split"] == "eval" else "FSD50K.dev_audio"
            wav = PA._load_wav(os.path.join(PA.FSD_ROOT, sub, clips[j]["fname"] + ".wav"))
            spec = mel(torch.from_numpy(wav)[None].to(DEVICE))[0].cpu().numpy()
            rows.append((i, j, name, spec, ha, ht))

    def target(i):
        vc = c.vp[(int(ds.src[i]), "val")]
        ti = int(ds.idx[i])
        return vc.paths[ti], vc.boxes[vc.box_off[ti]:vc.box_off[ti + 1]], vc.grid

    def hit(heat, boxes, grid):
        am = int(heat.argmax())
        cx, cy = (am % grid + 0.5) / grid, (am // grid + 0.5) / grid
        return any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in boxes)

    os.makedirs(args.out, exist_ok=True)
    for f in range(0, len(rows), args.per_fig):
        chunk = rows[f:f + args.per_fig]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(13, 3.6 * len(chunk)),
                                 gridspec_kw={"width_ratios": [1.3, 1, 1]})
        for r, (i, j, name, spec, ha, ht) in enumerate(chunk):
            ax = axes[r]
            ax[0].imshow(spec, origin="lower", aspect="auto", cmap="magma",
                         extent=(0, spec.shape[1] / 100, 0, spec.shape[0]))
            labels = [lab for lab in gt[clips[j]["fname"]] if lab not in ("Music", "Musical_instrument")][:3]
            lab = textwrap.fill(f"FSD50K {clips[j]['fname']}: {', '.join(labels)}", 60)
            ax[0].set_title(f"audio (prompt): {name}\n{lab}", fontsize=10)
            ax[0].set_xlabel("sec", fontsize=9)
            ax[0].set_yticks([])
            path, boxes, grid = target(i)
            tgt = Image.open(path).convert("RGB")
            overlay(ax[1], tgt, ha, boxes, "audio prompt", hit(ha, boxes, grid), grid)
            overlay(ax[2], tgt, ht, boxes, f'text: "{name}"', hit(ht, boxes, grid), grid)
        fig.tight_layout()
        out = os.path.join(args.out, f"sample_{f // args.per_fig:02d}.png")
        fig.savefig(out, dpi=80)
        plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    main()
