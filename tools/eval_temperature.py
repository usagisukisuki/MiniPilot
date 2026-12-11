"""eval_temperature.py - ヒートマップの softmax 温度を変えたときの AHP を測る

heatmap = softmax(logits / T)。T を変えても argmax は同じなので PA は変わらない。
AHP の SteerViT との差のうち、ヒートマップの鋭さ (温度) で説明できる分を見る。
T は val で選び、testA / testB で確かめる (val に合わせすぎていないか)。

使い方:
  bash tools/run_gpu0.sh tools/eval_temperature.py \\
      --tiny h8=./result/ckpts_minipilot_steervit_distill_gcafix_deep6_h8/best_model.pth --out ./analysis/temperature
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_by_type import SPLITS, loader  # noqa: E402
from test import (DEVICE, STEERVIT_GRID, STEERVIT_IMG_SIZE, avg_heatmap_precision,  # noqa: E402
                  load_tiny, pointing_accuracy)
import torch.nn.functional as F  # noqa: E402

TEMPS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]


@torch.no_grad()
def logits_tiny(m, imgs, texts):
    feats = m.forward(imgs, texts)
    return m.lin_seg_head(feats[:, m.vision_model.trunk.num_prefix_tokens:, :]).squeeze(-1).float()


@torch.no_grad()
def logits_sv(m, imgs, texts):
    x = F.interpolate(imgs, size=(STEERVIT_IMG_SIZE, STEERVIT_IMG_SIZE), mode="bicubic", align_corners=False) \
        if imgs.shape[-1] != STEERVIT_IMG_SIZE else imgs
    feats = m.forward(x, texts)
    return m.lin_seg_head(feats[:, m.vision_model.trunk.num_prefix_tokens:, :]).squeeze(-1).float()


@torch.no_grad()
def run(fn, grid, dl):
    pa, ahp = [], {t: [] for t in TEMPS}
    for imgs, bb, texts in dl:
        imgs, bb = imgs.to(DEVICE, non_blocking=True), bb.to(DEVICE, non_blocking=True)
        lg = fn(imgs, texts)
        pa.append(pointing_accuracy(lg, bb, grid).float().cpu())
        for t in TEMPS:
            ahp[t].append(avg_heatmap_precision(F.softmax(lg / t, -1), bb, grid).float().cpu())
    return {"PA": 100 * torch.cat(pa).mean().item(),
            "AHP": {str(t): 100 * torch.cat(v).mean().item() for t, v in ahp.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiny", action="append", required=True, help="name=ckpt")
    p.add_argument("--steervit-ckpt", default="./pretrained_weights/steervit_dinov2_base (1).pth")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--out", default="./analysis/temperature")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from steervit.model import SteerViT
    models = {"SteerViT": SteerViT.from_pretrained(args.steervit_ckpt, device=DEVICE).eval()}
    for t in args.tiny:
        name, ck = t.split("=", 1)
        models[name] = load_tiny(ck)

    res = {}
    for ds, sp in SPLITS:
        key = f"{ds}/{sp}"
        res[key] = {}
        for name, m in models.items():
            if name == "SteerViT":
                res[key][name] = run(lambda x, t: logits_sv(m, x, t), STEERVIT_GRID,
                                     loader(ds, sp, STEERVIT_IMG_SIZE, args.batch_size, args.num_workers))
            else:
                res[key][name] = run(lambda x, t: logits_tiny(m, x, t), m.grid_size,
                                     loader(ds, sp, m.img_size, args.batch_size, args.num_workers))
        print(f"  {key} done", flush=True)

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"temps": TEMPS, "results": res}, f, indent=1)

    for name in models:
        print(f"\n== {name}  AHP (%) vs T  (PA は T によらない)")
        print(f"{'split':<16} {'PA':>5} " + " ".join(f"{t:>5}" for t in TEMPS))
        for key, r in res.items():
            print(f"{key:<16} {r[name]['PA']:5.1f} " + " ".join(f"{r[name]['AHP'][str(t)]:5.1f}" for t in TEMPS))


if __name__ == "__main__":
    main()
