"""
eval_visa_text.py - VisA で言葉のプロンプトの異常セグメンテーションを測る (SteerViT の論文の表 8 と同じ指標)

プロンプト (10 文)・指標 (画素の AUROC / PRO / F1max、512×512)・モデルの経路は eval_anomaly.py (MVTec) と同じ。結果を見る前に決めたこと:
  - 画像は公式の 1cls 分割の test 全部
  - 物の名前は下の NAMES (フォルダ名の番号を取り、つながった単語を分けただけ)
  - マスクは 0 = 正常、1 以上 = 欠陥。512 への縮小で消える欠陥は、その画像の画素がすべて正常という扱いになる (枚数を表示)

使い方: bash tools/run_gpu0.sh tools/eval_visa_text.py --cats candle capsules --out ./result/anomaly_visa/text/a   (分けて並行に)
        python tools/eval_visa_text.py --merge ./result/anomaly_visa/text/a ./result/anomaly_visa/text/b
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_anomaly import DEV, EIGHT, EVAL, OBJECT, PROMPTS, Pilot, Steer, score  # noqa: E402
from eval_visa_ip import VisA, mask  # noqa: E402

NAMES = {"candle": "candle", "capsules": "capsules", "cashew": "cashew", "chewinggum": "chewing gum", "fryum": "fryum",
         "macaroni1": "macaroni", "macaroni2": "macaroni", "pcb1": "printed circuit board", "pcb2": "printed circuit board",
         "pcb3": "printed circuit board", "pcb4": "printed circuit board", "pipe_fryum": "pipe fryum"}
COLS = ["auroc", "pro", "f1max", "img_presence", "img_max"]


class VisAText(VisA):
    def __getitem__(self, i):
        p, _, gt = self.items[i]
        img = Image.open(p).convert("RGB")
        m = mask(gt, EVAL) if gt else np.zeros((EVAL, EVAL), bool)
        lab = ndimage.label(m, EIGHT)[0].astype(np.int32)
        return {s: t(img) for s, t in self.tf.items()}, torch.from_numpy(m), torch.from_numpy(lab)


def report(res):
    keys = list(next(iter(res.values())))
    print(f"\n平均 ({len(res)} 品目)      " + "".join(f"{c:>14}" for c in COLS))
    for k in keys:
        print(f"{k:<20}" + "".join(f"{np.mean([r[k][c] for r in res.values()]):14.1f}" for c in COLS))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--omni-ckpt", default="./result/ckpts_omni_img20_conv224/best_image.pth", help="読み込みに要るだけ (使わない)")
    p.add_argument("--steervit-ckpt", default="./pretrained_weights/steervit_dinov2_base (1).pth")
    p.add_argument("--cats", nargs="*", default=list(NAMES))
    p.add_argument("--out", default="./result/anomaly_visa/text")
    p.add_argument("--merge", nargs="*")
    a = p.parse_args()
    if a.merge:
        rs = [json.load(open(os.path.join(d, "result.json"))) for d in a.merge]
        res = {c: v for r in rs for c, v in r.items()}
        assert sorted(res) == sorted(NAMES) and sum(map(len, rs)) == len(NAMES)
        json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
        return report(res)
    pilot, steer, res = Pilot(a.base_ckpt, a.omni_ckpt), Steer(a.steervit_ckpt), {}
    for cat in a.cats:
        t0, ds = time.time(), VisAText(cat, (224, 336, 448))
        imgs, gt, lab = ds.load(workers=6)
        n_def = sum(x[2] is not None for x in ds.items)
        lost = n_def - int(gt.flatten(1).any(1).sum())
        gt, lab = gt.to(DEV), lab.to(DEV)
        texts, r = [q.format(NAMES[cat]) for q in PROMPTS + [OBJECT]], {}
        for tag, z in (("pilot224", pilot.text(imgs[224], texts)), ("pilot448", pilot.text(imgs[448], texts)),
                       ("steervit336", steer.text(imgs[336], texts))):
            r[f"{tag}/text1"], r[f"{tag}/text10"], r[f"{tag}/object"] = (score(q, gt, lab) for q in (z[:1], z[:10], z[10:]))
        res[cat] = r
        print(f"{cat:<11} n={len(ds)} 欠陥 {n_def} (縮小で消えた {lost})  {time.time() - t0:.0f}s  PRO  "
              + "  ".join(f"{k} {v['pro']:.1f}" for k, v in r.items()), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    report(res)


if __name__ == "__main__":
    main()
