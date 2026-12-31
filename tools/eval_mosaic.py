"""
eval_mosaic.py - MOSAIC (SteerViT の論文 §4.2): 4 枚を 2×2 に並べた画像で、CLS の注意が文で指示した物へ向くか

論文の組み合わせは公開されていないので作り直したもの。VOC2012 の seg val 1,449 枚を混ぜて (seed) 4 枚ずつ、正方形に余白を足して
2×2 に並べる = 363 枚 (最後の組は先頭の画像で埋める)。並べた画像に写っているクラスごとに、クラス名を文として入れ、
最終ブロックの CLS → パッチの attention (ヘッド平均) と正解の PR-AUC (average precision) を測り、(画像, クラス) の組で平均する。
  patch: モデルごとのパッチの格子で、そのクラスが半分以上を占めるパッチを正解にする (論文に書かれている形)
  pixel: attention を 448×448 に双線形で広げ、画素のマスクと比べる (格子の細かさが違うモデルどうしを比べられる)
attention のほかに、出力のヒートマップ (heat) も同じ正解で測る。文なし = 元の DINOv3 / DINOv2 (GCA を通さない)。

使い方: bash tools/run_gpu0.sh tools/eval_mosaic.py --models minipilot224 steervit --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dataset as D  # noqa: E402
from model import STEERVIT_CKPT, _patch_sa_capture, _unpatch_sa_capture, sa_cls_dist  # noqa: E402
from test import load_tiny  # noqa: E402

DEV, PIX = "cuda", 448
VOC = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
       "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv monitor"]


def square(img, fill, size, how):
    s = max(img.size)
    out = Image.new(img.mode, (s, s), fill)
    out.paste(img, ((s - img.width) // 2, (s - img.height) // 2))
    return out.resize((size, size), how)


def mosaic(root, names):
    im, gt = Image.new("RGB", (2 * PIX, 2 * PIX)), np.zeros((PIX, PIX), np.uint8)
    h = PIX // 2
    for k, n in enumerate(names):
        y, x = divmod(k, 2)
        im.paste(square(Image.open(f"{root}/JPEGImages/{n}.jpg").convert("RGB"), (0, 0, 0), PIX, Image.BICUBIC), (x * PIX, y * PIX))
        m = Image.fromarray(np.asarray(Image.open(f"{root}/SegmentationClass/{n}.png")))
        gt[y * h:(y + 1) * h, x * h:(x + 1) * h] = np.asarray(square(m, 0, h, Image.NEAREST))
    return im, gt


def ap(s, y, w):
    """s, y, w (B, n): スコア、正解、使う画素 (0 = 境界なので無視) → average precision (B,)。同点はまとめる。"""
    out = []
    for a, b, c in zip(s, y, w):
        a, o = a[c].sort(descending=True)
        b = b[c][o].double()
        tp = b.cumsum(0)
        last = torch.ones_like(b, dtype=torch.bool)
        last[:-1] = a[:-1] != a[1:]
        n = torch.arange(1, len(b) + 1, device=b.device)[last]
        tp = tp[last]
        out.append(float((torch.diff(tp, prepend=tp.new_zeros(1)) * tp / n).sum() / tp[-1]) * 100)
    return out


def load_model(name, args):
    """→ (前処理, fn(images, texts | None) → (features), trunk, head)"""
    if name == "steervit":
        from steervit.model import SteerViT
        m = SteerViT.from_pretrained(args.steervit_ckpt, device=DEV)
        return D._full_img_transform(336), m.forward, m.vision_model.trunk, m.lin_seg_head
    m = load_tiny(args.ckpt).to(DEV).eval()
    fn = lambda x, t: m(x, t) if t is not None else m.vision_model(x, None, gcas=nn.ModuleDict())  # noqa: E731
    return D._full_img_transform(int(name.removeprefix("minipilot"))), fn, m.vision_model.trunk, m.lin_seg_head


@torch.inference_mode()
def run(name, ims, gts, pairs, args):
    tf, fn, trunk, head = load_model(name, args)
    x = torch.stack([tf(i) for i in ims])
    att, npt, res = trunk.blocks[-1].attn, trunk.num_prefix_tokens, {}
    gts = torch.from_numpy(np.stack(gts)).to(DEV)
    for i in range(0, len(pairs), 32):
        q = pairs[i:i + 32]
        im, c = torch.tensor([p[0] for p in q]), torch.tensor([p[1] for p in q], device=DEV)
        g = gts[im.to(DEV)]
        y, ok = g == c[:, None, None], g != 255
        for cond in ("none", "name", "the"):
            t = None if cond == "none" else [("the " if cond == "the" else "") + VOC[p[1] - 1] for p in q]
            _patch_sa_capture(att)
            f = fn(x[im].to(DEV), t)
            maps = {"attn": sa_cls_dist(_unpatch_sa_capture(att), npt).float()}
            if t is not None:
                maps["heat"] = head(f[:, npt:]).squeeze(-1).float()
            for k, h in maps.items():
                n = int(round(h.shape[1] ** 0.5))
                frac = F.interpolate(y[:, None].float(), size=(n, n), mode="area").flatten(1)
                yp = frac >= 0.5
                yp |= (frac == frac.amax(1, keepdim=True)) & ~yp.any(1, keepdim=True)   # 小さすぎる物は一番重なるパッチ
                up = F.interpolate(h.view(-1, 1, n, n), size=(PIX, PIX), mode="bilinear", align_corners=False).flatten(1)
                res.setdefault(f"{k}/{cond}/patch", []).extend(ap(h, yp, torch.ones_like(yp)))
                res.setdefault(f"{k}/{cond}/pixel", []).extend(ap(up, y.flatten(1), ok.flatten(1)))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/home/kato/minipilot_voc/VOCdevkit/VOC2012")
    p.add_argument("--models", nargs="+", default=["minipilot224", "minipilot336", "minipilot448", "steervit"])
    p.add_argument("--ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--steervit-ckpt", default=STEERVIT_CKPT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max", type=int, default=None, help="動作確認用に画像の数を減らす")
    p.add_argument("--out", default="./result/mosaic")
    a = p.parse_args()
    ids = open(f"{a.root}/ImageSets/Segmentation/val.txt").read().split()
    ids = list(np.random.default_rng(a.seed).permutation(ids))
    n = -(-len(ids) // 4)
    ids += ids[:4 * n - len(ids)]
    with ThreadPoolExecutor(8) as ex:
        ims, gts = zip(*ex.map(lambda i: mosaic(a.root, ids[4 * i:4 * i + 4]), range(min(n, a.max or n))))
    pairs = [(i, int(c)) for i, g in enumerate(gts) for c in np.unique(g) if 0 < c < 255]
    print(f"画像 {len(ims)}  (画像, クラス) の組 {len(pairs)}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    if a.max:
        ims[0].save(os.path.join(a.out, "example.png"))
        from sklearn.metrics import average_precision_score
        s, y = torch.rand(1, 5000).mul(50).round(), torch.rand(1, 5000) > 0.8
        print("AP の確認 (sklearn との差)", ap(s, y, torch.ones_like(y))[0] - 100 * average_precision_score(y[0], s[0]))
    for name in a.models:
        t0, res = time.time(), run(name, ims, gts, pairs, a)
        json.dump({"pairs": pairs, "ap": res}, open(os.path.join(a.out, f"{name}_seed{a.seed}{'_test' if a.max else ''}.json"), "w"))
        rng = np.random.default_rng(0)
        g = np.array([q[0] for q in pairs])
        for k, v in res.items():
            s, c = np.bincount(g, v, len(ims)), np.bincount(g, minlength=len(ims))
            j = rng.integers(0, len(ims), (2000, len(ims)))
            lo, hi = np.percentile(s[j].sum(1) / c[j].sum(1), [2.5, 97.5])
            print(f"{name:13s} {k:17s} {np.mean(v):5.1f} [{lo:.1f}, {hi:.1f}]", flush=True)
        print(f"  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
