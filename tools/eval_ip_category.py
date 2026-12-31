"""
eval_ip_category.py - 画像プロンプト (image_prompt.OmniMatchPilot) を、既存の visual prompt / omni と同じ「同じ種類の物を探す」問題で測る

docs/results.md の Visual prompt / Omni prompt の表と同じ val (tools/train_vp.py の VPDataset、fixed_ref、seed 0)。target・見本・写っていない物の見本・
指標はすべて同じで、見本の切り出しだけが違う (元の omni = 枠を 10% 広げる、OmniMatchPilot = 枠の 2 倍の範囲を元画像から切り出す)。
元の omni も一緒に測り、1 件ごとの差から 95% 区間 (見本を引き直すブートストラップ) を出す。

使い方: bash tools/run_gpu0.sh tools/eval_ip_category.py coco [--n 500] [--out ./result/ip_category]   (coco / lvis / mapillary)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from eval_anomaly import Pilot  # noqa: E402
from image_prompt import load_image_prompt  # noqa: E402
from model import _PromptView  # noqa: E402
from train_image_prompt import free_cpu  # noqa: E402
from train_vp import VPCache, VPDataset, VPMetrics, evaluate  # noqa: E402


class Wide(VPDataset):
    """見本を、元画像から枠の 2 倍の範囲で切り出す (image_prompt の学習と同じ)。"""

    def load_ref(self, j):
        im = Image.open(self.c.img_path[int(self.c.ref_img[j])]).convert("RGB")
        W, H = im.size
        x1, y1, x2, y2 = np.clip(self.c.ref_bbox[j] / np.array([W, H, W, H]), 0, 1).tolist()
        w, h = x2 - x1, y2 - y1
        l, t, r, b = max(0, x1 - w / 2), max(0, y1 - h / 2), min(1, x2 + w / 2), min(1, y2 + h / 2)
        ref = im.resize((224, 224), Image.BICUBIC, box=(l * W, t * H, r * W, b * H))
        return ref, torch.tensor([(x1 - l) / (r - l), (y1 - t) / (b - t), (x2 - l) / (r - l), (y2 - t) / (b - t)], dtype=torch.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["coco", "lvis", "mapillary"])
    p.add_argument("--ckpt", default="./result/ckpts_ip_omni_distill_full/best_model.pth")
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--omni-ckpt", default="./result/ckpts_omni_img20_conv224/best_image.pth")
    p.add_argument("--n", type=int, default=None, help="先頭から等間隔に n 件だけ (試すとき)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="./result/ip_category")
    a = p.parse_args()
    D.set_image_cache("/data2/kato/dataset/img_cache_224")
    c = VPCache(f"/data2/kato/dataset/vp_cache_{a.name}", "val")
    res, per = {}, {}
    for tag, cls in (("元の omni", VPDataset), ("画像プロンプト", Wide)):
        ds = cls(c, fixed_ref=True, seed=0, ref_mode="crop", ref_size=224, with_neg=True)
        if a.n:
            ds = Subset(ds, np.linspace(0, len(ds) - 1, a.n).astype(int).tolist())
        m = _PromptView(Pilot(a.base_ckpt, a.omni_ckpt).omni, "image") if cls is VPDataset else load_image_prompt(a.ckpt)
        vm = VPMetrics(c)
        r = evaluate(m, DataLoader(ds, 128, num_workers=a.workers, pin_memory=True, worker_init_fn=free_cpu), vm, 0.5)
        res[tag], per[tag] = r, vm.per_sample()
        q = r["presence"]
        print(f"{a.name} {tag}: 件数 {r['n']}  PA {r['pa']:.1f}  AHP {r['ahp']:.1f}  AUROC {q['auroc'] * 100:.1f}  正解率 {q['acc'] * 100:.1f}", flush=True)
        del m
    x, y = per.values()
    assert x["idx"] == y["idx"]
    img, g = np.unique(c.t_img[np.array(x["idx"])], return_inverse=True)   # 同じ画像の target はまとめて引く
    rng = np.random.default_rng(0)
    for k, s in (("pa", 100), ("ahp", 100)):
        d = (np.array(y[k]) - np.array(x[k])) * s
        num, cnt = np.bincount(g, d), np.bincount(g)
        w = rng.integers(0, len(img), (2000, len(img)))
        bs = num[w].sum(1) / cnt[w].sum(1)
        res[f"差 {k}"] = [d.mean(), *np.quantile(bs, [.025, .975])]
        print(f"{a.name} {k.upper()} の差 {d.mean():+.1f} [{np.quantile(bs, .025):+.1f}, {np.quantile(bs, .975):+.1f}]", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"{a.name}{f'_{a.n}' if a.n else ''}.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
