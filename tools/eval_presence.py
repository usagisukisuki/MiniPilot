"""
eval_presence.py - 「写っているか」(presence) の評価

スコア s = presence_score(パッチのロジット) = log mean exp(z)、σ(s) が写っている確率、s > 0 で「写っている」。

評価の組 (どちらも学習に使っていない画像):
  presence val (--index/val.json): COCO val2017 の画像ごとにポジ名 1・ネガ名 1・ネガ表現 1 (学習中の val と同じ組)
  RefCOCO val の表現 (ポジ表現): 指している物体は写っているので y=1。表現のポジの取りこぼしを見る
--ckpts に "steervit" と書くとオリジナルの SteerViT (--steervit-ckpt) を同じ指標で評価する。

指標:
  AUROC  ポジ名 vs ネガ名 / ポジ名 vs ネガ表現 / ポジ表現 (RefCOCO) vs ネガ表現
  正解率 (しきい値 0): 全体 / ポジ名 / ネガ名 / ネガ表現 / ポジ表現 (RefCOCO)
  BCE    presence val の BCE
  best-thr acc  presence val で正解率が最大になるしきい値とその正解率 (presence を学習していないモデルとの比較用)

使い方:
  bash tools/run_gpu0.sh tools/eval_presence.py \
      --ckpts ./result/ckpts_minipilot_steervit_distill_gcafix_deep6_h8_mlp_mask/best_model.pth \
              ./result/ckpts_minipilot_presence/best_model.pth \
      --names base presence --out ./result/ckpts_minipilot_presence/logs/presence_eval.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import COCO_ROOT, PresenceValDataset, RefCOCOLocalDataset, presence_collate  # noqa: E402
from model import STEERVIT_CKPT, STEERVIT_GRID, STEERVIT_IMG_SIZE, presence_score  # noqa: E402
from test import DEVICE, load_tiny  # noqa: E402
from train import auroc  # noqa: E402


class Scorer:
    """パッチのロジットを返すモデル。ckpt = "steervit" ならオリジナルの SteerViT (336px, 24×24)、
    それ以外は TinySteerViT のチェックポイント。"""

    def __init__(self, ckpt: str, steervit_ckpt: str = STEERVIT_CKPT):
        if ckpt == "steervit":
            from steervit.model import SteerViT
            self.sv = SteerViT.from_pretrained(steervit_ckpt, device=DEVICE)
            self.sv.eval()
            self.img_size, self.grid = STEERVIT_IMG_SIZE, STEERVIT_GRID
        else:
            self.sv = load_tiny(ckpt)
            self.img_size, self.grid = self.sv.img_size, self.sv.grid_size
        self.npre = self.sv.vision_model.trunk.num_prefix_tokens
        self.topk = getattr(self.sv, "presence_topk", 0)   # presence_score の topk (SteerViT は 0)

    @torch.no_grad()
    def logits(self, imgs: torch.Tensor, texts: list[str]) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = self.sv(imgs.to(DEVICE, non_blocking=True), texts)
            return self.sv.lin_seg_head(f[:, self.npre:]).squeeze(-1).float()


def scores(m: Scorer, loader) -> np.ndarray:
    return torch.cat([presence_score(m.logits(b[0], list(b[2])), m.topk).cpu() for b in loader]).numpy()


def best_threshold(s: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """正解率が最大になるしきい値 (s > t でポジ) と正解率。"""
    cand = np.unique(s)
    best_t, best_a = 0.0, -1.0
    for t in np.concatenate([[cand[0] - 1], (cand[:-1] + cand[1:]) / 2]):
        a = float(((s > t) == (y == 1)).mean())
        if a > best_a:
            best_t, best_a = float(t), a
    return best_t, best_a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--names", nargs="+", default=None)
    p.add_argument("--steervit-ckpt", default=STEERVIT_CKPT, help='--ckpts に "steervit" と書いたときの重み')
    p.add_argument("--index", default="./result/presence_index")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    names = args.names or [os.path.basename(os.path.dirname(c)) for c in args.ckpts]

    results = {}
    for name, ckpt in zip(names, args.ckpts):
        sv = Scorer(ckpt, args.steervit_ckpt)
        pv = PresenceValDataset(args.index, full_img_size=sv.img_size)
        rc = RefCOCOLocalDataset(refcoco_dir=os.path.join(COCO_ROOT, "refcoco"), coco_root=COCO_ROOT,
                                 split="val", full_img_size=sv.img_size, seed=0, fix_text=True)
        mk = lambda ds: DataLoader(ds, batch_size=args.batch_size, shuffle=False,  # noqa: E731
                                   num_workers=args.num_workers, pin_memory=True,
                                   collate_fn=presence_collate if ds is pv else None)
        s_pv = scores(sv, mk(pv))
        s_rc = scores(sv, mk(rc))

        y = np.array([it[2] for it in pv.items])
        kind = np.array([it[3] for it in pv.items])
        pos_n = s_pv[y == 1]
        neg_n = s_pv[(y == 0) & (kind == "name")]
        neg_e = s_pv[(y == 0) & (kind == "expr")]
        thr, acc_thr = best_threshold(s_pv, y)
        r = {
            "ckpt": ckpt,
            "n": {"pos_name": len(pos_n), "neg_name": len(neg_n), "neg_expr": len(neg_e), "pos_expr": len(s_rc)},
            "auroc_name": auroc(pos_n, neg_n),
            "auroc_expr": auroc(pos_n, neg_e),
            "auroc_expr_expr": auroc(s_rc, neg_e),
            "bce": float(F.binary_cross_entropy_with_logits(torch.from_numpy(s_pv).float(),
                                                            torch.from_numpy(y).float())),
            "acc": float(((s_pv > 0) == (y == 1)).mean()),
            "acc_pos_name": float((pos_n > 0).mean()),
            "acc_neg_name": float((neg_n <= 0).mean()),
            "acc_neg_expr": float((neg_e <= 0).mean()),
            "acc_pos_expr": float((s_rc > 0).mean()),
            "best_thr": thr,
            "best_thr_acc": acc_thr,
            "mean_s": {"pos_name": float(pos_n.mean()), "neg_name": float(neg_n.mean()),
                       "neg_expr": float(neg_e.mean()), "pos_expr": float(s_rc.mean())},
        }
        results[name] = r
        del sv
        torch.cuda.empty_cache()

    cols = [("auroc_name", "AUROC 名"), ("auroc_expr", "AUROC 名vs表現"), ("auroc_expr_expr", "AUROC 表現"),
            ("bce", "BCE"), ("acc", "acc"), ("acc_pos_name", "ポジ名"), ("acc_neg_name", "ネガ名"),
            ("acc_neg_expr", "ネガ表現"), ("acc_pos_expr", "ポジ表現"), ("best_thr_acc", "best-thr acc")]
    print("\n" + "model".ljust(12) + "".join(c[1].rjust(14) for c in cols) + "   thr")
    for name, r in results.items():
        print(name.ljust(12) + "".join(f"{r[k]:14.4f}" for k, _ in cols) + f"  {r['best_thr']:.3f}")
    print("\n平均 s:")
    for name, r in results.items():
        print(f"  {name:12s} " + "  ".join(f"{k}={v:+.3f}" for k, v in r["mean_s"].items()))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"→ {args.out}")


if __name__ == "__main__":
    main()
