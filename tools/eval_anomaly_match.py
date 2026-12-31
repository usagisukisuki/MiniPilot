"""
eval_anomaly_match.py - 欠陥画像 1 枚 + 欠陥の枠をプロンプトにした異常検知 (学習なし、MVTec AD)

omni は見本を短い特徴に変える段階で欠陥の情報を失う (tools/diag_anomaly.py)。ここでは見本のパッチ特徴をそのまま照合する。
  特徴  : MiniPilot の凍結 DINOv3 (448px → 28×28) のブロック 5 の出力と最終層をつないだもの (GCA は通さない)
  見本  : 欠陥画像を回転・反転した 8 通り。枠の中 = 欠陥、枠の外 = 同じ画像の正常な部分 (正常画像は使わない)
  スコア: (1 − 枠の外との最大類似度) + 0.25 × 枠の中との最大類似度
見本の選び方は eval_anomaly.py の omni と同じ (一番大きい欠陥の bbox、--shots 回引き直し、見本の画像は評価から外す)。

使い方: bash tools/run_gpu0.sh tools/eval_anomaly_match.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag_anomaly import CATS, RES, categories, summary  # noqa: E402
from eval_anomaly import DEV, EIGHT, auroc, load_mask, pixel_metrics, upsample  # noqa: E402
from ovd_heatmap import HeatmapPatchEncoder  # noqa: E402
from test import load_tiny  # noqa: E402


def dihedral(x):
    """(..., H, W) → 回転・反転した 8 通り (8, ..., H, W)。"""
    return torch.stack([torch.rot90(q, k, (-2, -1)) for q in (x, x.flip(-1)) for k in range(4)])


class DefectMatcher:
    def __init__(self, base_ckpt: str, size: int = 448, lam: float = 0.25):
        self.enc = HeatmapPatchEncoder(load_tiny(base_ckpt), size=size, levels=1).to(DEV).eval()
        self.kv = self.enc.encode_text(["x"])                      # GCA を外すので中身は使われない
        self.enc.gcas = {}
        self.g, self.lam = size // 16, lam

    @torch.no_grad()
    def features(self, x):
        """(N, 3, S, S) → 正規化したパッチ特徴 (N, g², 2d)。"""
        e, out = self.enc, []
        for q in x.split(32):
            low = e.coarse_lower(q.to(DEV))
            top = e.upper(low, e.rope(e.coarse_xy), *self.kv)
            out.append(torch.cat([F.normalize(low[:, e.npt:].float(), dim=-1), F.normalize(top.float(), dim=-1)], -1) / 2 ** 0.5)
        return torch.cat(out)

    def prompt(self, img, box, rotate=True):
        """欠陥画像 (3, S, S)、枠 (相対 xyxy) → (枠の中の特徴, 枠の外の特徴)。"""
        g = self.g
        e = torch.arange(g + 1) / g
        ov = [(torch.minimum(e[1:], box[k + 2]) - torch.maximum(e[:-1], box[k])).clamp(min=0) * g for k in (0, 1)]
        cov = ov[1][:, None] * ov[0][None]                         # 枠が各マスを覆う割合
        ims, covs = (dihedral(img), dihedral(cov)) if rotate else (img[None], cov[None])
        f, c = self.features(ims).flatten(0, 1), covs.flatten().to(DEV)
        inside, outside = c >= min(0.5, float(c.max())) - 1e-6, c == 0
        if outside.float().mean() < 0.025:                         # 枠がほぼ画像全体なら、覆う割合の小さいマスを正常とみなす
            outside = c <= c.quantile(0.2)
        return f[inside], f[outside]

    def score(self, feats, prompt):
        """(N, g², 2d) → (合わせたスコア, 枠の外との違いだけ)、どちらも (N, g²)。"""
        pos, neg = prompt
        near = lambda b: torch.cat([(t @ b.T).amax(-1) for t in feats.split(16)])
        nov = 1 - near(neg)
        return nov + self.lam * near(pos), nov


    def score_type(self, feats, prompt, k: int = 5):
        """見本と同じ種類の欠陥だけに反応するスコア (N, g²)。
        ずれ = パッチ − 近い正常パッチ (枠の外) k 個の平均。ずれの大きさ (見本の欠陥の大きさで頭打ち) × 見本の欠陥とのずれの向きの近さ²。"""
        pos, neg = prompt

        def resid(x):
            v, j = (x @ neg.T).topk(min(k, len(neg)), -1)
            return 1 - v[..., 0], F.normalize(x - neg[j].mean(-2), dim=-1)
        nd, rd = resid(pos)
        core = nd >= nd.quantile(0.5)                              # 枠の中の正常なパッチを除く
        rd, tau, out = rd[core], nd[core].median(), []
        for t in feats.split(16):
            nov, r = resid(t)
            out.append((nov / tau).clamp(max=1) * (r @ rd.T).amax(-1).clamp(min=0) ** 2)
        return torch.cat(out)


def bbox(ds, i):
    m = load_mask(ds.items[i][2])
    lab, _ = ndimage.label(m, EIGHT)
    ys, xs = ndimage.find_objects(lab)[int(np.bincount(lab.ravel())[1:].argmax())]
    return torch.tensor([xs.start / m.shape[1], ys.start / m.shape[0], xs.stop / m.shape[1], ys.stop / m.shape[0]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--shots", type=int, default=10)
    p.add_argument("--out", default=os.path.join(RES, "match"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    M, res = DefectMatcher(a.base_ckpt), {}
    for c, ds, imgs, gt, lab, z in categories((448,)):
        T, y, acc, keep_maps = M.features(imgs[448]), gt.flatten(1).any(1), {}, []
        for i in z["ref_idx"][:a.shots].tolist():
            keep = torch.arange(len(ds), device=DEV) != i
            box = bbox(ds, i)
            full, nov = M.score(T, M.prompt(imgs[448][i], box))
            plain = M.score(T, M.prompt(imgs[448][i], box, rotate=False))[0]
            for k, v in (("違い + 近さ (回転あり)", full), ("違いだけ (回転あり)", nov), ("違い + 近さ (回転なし)", plain)):
                acc.setdefault(k, []).append({**pixel_metrics(upsample(v[keep]), gt[keep], lab[keep]),
                                              "img": auroc(v[keep].amax(-1), y[keep])})
            keep_maps.append(full.half().cpu().numpy())
        np.savez(os.path.join(a.out, f"{c}.npz"), score=np.stack(keep_maps), ref_idx=z["ref_idx"][:a.shots].numpy())
        res[c] = {k: {**{m: float(np.mean([r[m] for r in v])) for m in v[0]}, "shots": v} for k, v in acc.items()}
    summary(res, ("auroc", "pro", "f1max", "img"))
    for k in res[CATS[0]]:
        s = {m: np.array([np.mean([res[c][k]["shots"][j][m] for c in CATS]) for j in range(a.shots)]) for m in ("pro", "img")}
        print(f"{k}: 引き直しの std PRO {s['pro'].std():.1f} 画像 {s['img'].std():.1f}  後半 5 回 (設計に使っていない見本) PRO {s['pro'][5:].mean():.1f}")
    print("種類ごと (PRO / 画像の AUROC):", "  ".join(
        f"{c} {res[c]['違い + 近さ (回転あり)']['pro']:.0f}/{res[c]['違い + 近さ (回転あり)']['img']:.0f}" for c in CATS))
    json.dump({"args": vars(a), "per_category": res}, open(os.path.join(a.out, "result.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
