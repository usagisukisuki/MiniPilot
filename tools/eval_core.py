"""
eval_core.py - CORE (SteerViT の論文 arXiv:2604.02327 §4.1): 文で指示した物が写っている画像を、同じ場面の画像から探せるか

画像全体の特徴 (最終層の CLS、SteerViT の get_global_features と同じ) だけを使う。同じ場面 (約 400〜500 枚) の全画像を同じ文
(探す物の説明) を入れて特徴にし、その物を描き足した画像 1 枚から cos 類似度で一番近い画像を引いて、同じ物があれば正解。
元の写真が同じ画像は除く。公式の core_eval.py と同じ手順 (Precision@1)。
  正しい文 : 探す物の説明        誤った文 : 同じ場面のほかの 4 つの物の説明 (4 通りの平均。文の内容に頼っているなら下がる)
  文なし   : 元の DINOv3 / DINOv2 (GCA を通さない)
前処理はモデルごとに学習時と同じ (MiniPilot は縦横比を無視して縮小、SteerViT は公式の get_transforms)。
MiniPilot のパッチの平均 (mean) も参考に出す。主な指標は CLS と決めてから測る。

データ: https://huggingface.co/datasets/JonaRuthardt/CORE の parquet 2 個 (研究用途のみ。リポジトリには入れない)
使い方: bash tools/run_gpu0.sh tools/eval_core.py --models minipilot224 minipilot448 steervit
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dataset as D  # noqa: E402
from model import STEERVIT_CKPT  # noqa: E402
from test import load_tiny  # noqa: E402

DEV = "cuda"


def load_model(name, args):
    """→ (前処理, fn(images, texts | None) → {特徴の名前: (B, d)})"""
    if name == "steervit":
        from steervit.model import SteerViT
        m = SteerViT.from_pretrained(args.steervit_ckpt, device=DEV)
        return m.get_transforms(), lambda x, t: {"cls": m.get_global_features(x, t)}
    m = load_tiny(args.ckpt).to(DEV).eval()
    npt = m.vision_model.trunk.num_prefix_tokens

    def fn(x, t):
        f = m(x, t) if t is not None else m.vision_model(x, None, gcas=nn.ModuleDict())
        return {"cls": f[:, 0], "mean": f[:, npt:].mean(1)}
    return D._full_img_transform(int(name.removeprefix("minipilot"))), fn


def retrieve(f, base, pos):
    """f (N, d) 正規化済み、pos = 探す物がある画像。→ pos の各画像を問い合わせにしたときの正解 (0/1)"""
    s = f[pos] @ f.T
    s[base[pos][:, None] == base[None]] = -torch.inf
    return pos[s.argmax(1)].float()


@torch.inference_mode()
def run(name, rows, args):
    tf, fn = load_model(name, args)
    with ThreadPoolExecutor(8) as ex:
        imgs = torch.stack(list(ex.map(lambda b: tf(Image.open(io.BytesIO(b)).convert("RGB")), rows["bytes"])))
    hits = {}                                                      # (特徴, 条件) → {行番号: 正解}
    for sc in sorted(set(rows["scene"])):
        idx = np.flatnonzero(rows["scene"] == sc)
        x, obj = imgs[idx].to(DEV), rows["object"][idx]
        base = torch.tensor(np.unique(rows["image_id"][idx], return_inverse=True)[1], device=DEV)
        objs = sorted(set(obj))
        pos = {o: torch.tensor(obj == o, device=DEV) for o in objs}
        for o in [None] + objs:
            text = None if o is None else rows["prompt"][idx][obj == o][0]
            out = []
            for i in range(0, len(x), 64):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                    out.append(fn(x[i:i + 64], None if o is None else [text] * len(x[i:i + 64])))
            for k in out[0]:
                f = F.normalize(torch.cat([q[k] for q in out]).float(), dim=-1)
                assert torch.isfinite(f).all()
                for q in objs:                                     # o の文を入れた特徴で q を探す
                    cond = "none" if o is None else "right" if o == q else "wrong"
                    h = retrieve(f, base, pos[q]).cpu().numpy()
                    for r, v in zip(idx[obj == q], h):
                        hits.setdefault((k, cond), {}).setdefault(int(r), []).append(float(v))
    return {f"{k}/{c}": [float(np.mean(v[r])) for r in range(len(rows["scene"]))] for (k, c), v in hits.items()}


def boot(d, groups, n=2000):
    """元の写真ごとに引き直した平均の 95% 区間"""
    u, g = np.unique(groups, return_inverse=True)
    s, c = np.bincount(g, d), np.bincount(g)
    j = np.random.default_rng(0).integers(0, len(u), (n, len(u)))
    return np.percentile(s[j].sum(1) / c[j].sum(1), [2.5, 97.5]) * 100


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/home/kato/minipilot_core")
    p.add_argument("--models", nargs="+", default=["minipilot224", "minipilot448", "steervit"])
    p.add_argument("--ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--steervit-ckpt", default=STEERVIT_CKPT)
    p.add_argument("--amp", action="store_true", help="bf16 (既定は公式と同じ fp32)")
    p.add_argument("--out", default="./result/core")
    a = p.parse_args()
    t = pq.ParquetFile
    rs = [r for q in sorted(os.listdir(a.data)) if q.endswith(".parquet") for r in t(os.path.join(a.data, q)).read().to_pylist()]
    rows = {k: np.array([r[k] for r in rs]) for k in ("scene", "object", "image_id", "prompt")}
    rows["bytes"] = [r["image"]["bytes"] for r in rs]
    grp = np.char.add(np.char.add(rows["scene"].astype(str), "/"), rows["image_id"].astype(str))
    scenes = sorted(set(rows["scene"]))
    print(f"{len(rs)} 枚 " + "  ".join(f"{s}={int((rows['scene'] == s).sum())}" for s in scenes), flush=True)
    os.makedirs(a.out, exist_ok=True)
    for name in a.models:
        t0, res = time.time(), run(name, rows, a)
        json.dump({"group": grp.tolist(), "scene": rows["scene"].tolist(), "object": rows["object"].tolist(), "hits": res},
                  open(os.path.join(a.out, f"{name}.json"), "w"))
        for k, v in res.items():
            v = np.array(v)
            lo, hi = boot(v, grp)
            print(f"{name:13s} {k:11s} {v.mean() * 100:5.1f} [{lo:.1f}, {hi:.1f}]  "
                  + " ".join(f"{s}={v[rows['scene'] == s].mean() * 100:.1f}" for s in scenes), flush=True)
        print(f"  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
