"""
eval_anomaly.py - MVTec AD で MiniPilot / omni / SteerViT の異常セグメンテーションを測る (docs/ovd.md)

異常検知用の学習はしない。ヒートマップ (SteerViT の get_heatmaps と同じ softmax → 双線形で拡大) をそのまま異常マップにする。
  テキスト: "the anomaly in the <object>." の 1 文 (text1) と、下の 10 文のヒートマップの平均 (text10)
  画像    : 同じカテゴリの別の異常画像 1 枚から、一番大きい欠陥を切り出して omni に入れる (1-shot、--shots 回引き直して平均)。
            参照に使った画像は評価から外す
対照 (異常ではなく物体や画像の中央に反応しているだけかを見る):
  object  : "the <object>." / normal: 同じ位置を正常画像 (train/good) から切り出した参照 / center: 中央が高い固定のマップ

指標はカテゴリごとに計算して 15 カテゴリで平均する。画素の AUROC / F1max / PRO (FPR 0.3 まで、連結成分ごとの再現率の平均) は
512×512 で、画像の AUROC は presence のスコア (log mean exp) とヒートマップの最大値で測る。

使い方:
  bash tools/run_gpu0.sh tools/eval_anomaly.py --check          # 指標とモデルの経路の確認
  bash tools/run_gpu0.sh tools/eval_anomaly.py --out ./result/anomaly_mvtec
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dataset as D  # noqa: E402
from model import OmniPromptPilot, presence_score  # noqa: E402
from ovd_heatmap import HeatmapPatchEncoder  # noqa: E402
from test import load_tiny  # noqa: E402

DEV = "cuda"
EVAL = 512                       # 指標を測る解像度
FPR_LIMIT = 0.3
EIGHT = np.ones((3, 3), int)     # 8 連結
# 結果を見る前に決めた 10 文 (SteerViT の論文は 1 文目しか載せていない)
PROMPTS = ["the anomaly in the {}.", "the defect in the {}.", "the damage on the {}.", "the damaged part of the {}.",
           "the defective area of the {}.", "the flaw in the {}.", "the abnormal region of the {}.",
           "the broken part of the {}.", "the imperfection on the {}.", "the unusual spot on the {}."]
OBJECT = "the {}."


# ─── データ ────────────────────────────────────────────────────────────────────

def load_mask(path, size=None) -> np.ndarray:
    m = Image.open(path).convert("L")
    if size:
        m = m.resize((size, size), Image.NEAREST)
    return np.asarray(m) > 127


class MVTec(Dataset):
    """1 カテゴリのテスト画像 → (モデルごとの大きさの画像, マスク, 連結成分の番号)。"""

    def __init__(self, root: str, cat: str, sizes=(224, 336, 448)):
        self.root, self.cat, self.sizes = Path(root), cat, sizes
        self.items = []
        for d in sorted((self.root / cat / "test").iterdir()):
            for p in sorted(d.glob("*.png")):
                gt = None if d.name == "good" else self.root / cat / "ground_truth" / d.name / f"{p.stem}_mask.png"
                self.items.append((p, d.name, gt))
        self.tf = {s: D._full_img_transform(s) for s in sizes}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, _, gt = self.items[i]
        img = Image.open(p).convert("RGB")
        m = load_mask(gt, EVAL) if gt else np.zeros((EVAL, EVAL), bool)
        lab = ndimage.label(m, EIGHT)[0].astype(np.int32)
        return {s: t(img) for s, t in self.tf.items()}, torch.from_numpy(m), torch.from_numpy(lab)

    def load(self, workers=12):
        out = list(DataLoader(self, batch_size=16, num_workers=workers))
        return ({s: torch.cat([o[0][s] for o in out]) for s in self.sizes},
                torch.cat([o[1] for o in out]), torch.cat([o[2] for o in out]))

    def reference(self, shot: int, size: int):
        """異常画像を 1 枚選び、一番大きい欠陥の bbox を切り出す → (番号, 欠陥の参照, 正常の参照, 切り出し内の bbox)。"""
        rng = np.random.default_rng([shot, sorted(p.name for p in self.root.iterdir()).index(self.cat)])
        i = int(rng.choice([k for k, x in enumerate(self.items) if x[2]]))
        p, _, gt = self.items[i]
        lab, n = ndimage.label(load_mask(gt), EIGHT)
        ys, xs = ndimage.find_objects(lab)[int(np.bincount(lab.ravel())[1:].argmax())]
        goods = sorted((self.root / self.cat / "train" / "good").glob("*.png"))
        g = goods[int(rng.integers(len(goods)))]
        tf, refs = D._full_img_transform(size), []
        x1, y1, x2, y2 = xs.start, ys.start, xs.stop, ys.stop
        for q in (p, g):                                          # tools/build_vp_crops.py と同じ (各辺 10% 広げる)
            im = Image.open(q).convert("RGB")
            W, H = im.size
            cw, ch = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
            a, b, c, d = max(0., x1 - cw), max(0., y1 - ch), min(float(W), x2 + cw), min(float(H), y2 + ch)
            refs.append(tf(im.resize((size, size), Image.BICUBIC, box=(a, b, c, d))))
        box = torch.tensor([(x1 - a) / (c - a), (y1 - b) / (d - b), (x2 - a) / (c - a), (y2 - b) / (d - b)])
        return i, refs[0], refs[1], box.float().clamp(0, 1)


# ─── 指標 ──────────────────────────────────────────────────────────────────────

def pixel_metrics(maps, gt, lab) -> dict:
    """maps (N, H, W) float、gt (N, H, W) bool、lab (N, H, W) 画像ごとの連結成分の番号 (0 = 背景)。すべて同じ device。"""
    n = lab.flatten(1).amax(1)
    off = torch.cumsum(n, 0) - n
    rid = torch.where(lab > 0, lab + off[:, None, None], 0).flatten().long()
    K = int(n.sum())
    area = torch.bincount(rid, minlength=K + 1).double()
    w = (1 / area.clamp(min=1) / K)[rid]
    w[rid == 0] = 0
    s, o = maps.float().flatten().sort(descending=True)
    g = gt.flatten()[o]
    last = torch.ones_like(g)
    last[:-1] = s[:-1] != s[1:]                                    # 同点はまとめて 1 つのしきい値にする
    tp, fp, pro = g.cumsum(0)[last].double(), (~g).cumsum(0)[last].double(), w[o].cumsum(0)[last]
    z = tp.new_zeros(1)
    P, N = tp[-1], fp[-1]
    fpr, tpr, pro = torch.cat([z, fp / N]), torch.cat([z, tp / P]), torch.cat([z, pro])
    k = int((fpr <= FPR_LIMIT).sum())                              # fpr[k-1] <= limit < fpr[k]
    a = torch.trapezoid(pro[:k], fpr[:k])
    if k < len(fpr):
        f0, f1, p0, p1 = fpr[k - 1], fpr[k], pro[k - 1], pro[k]
        pl = p0 + (p1 - p0) * (FPR_LIMIT - f0) / (f1 - f0)
        a = a + (p0 + pl) / 2 * (FPR_LIMIT - f0)
    return {"auroc": float(torch.trapezoid(tpr, fpr)) * 100, "pro": float(a) / FPR_LIMIT * 100,
            "f1max": float((2 * tp / (tp + fp + P)).max()) * 100}


def auroc(score, y) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y.cpu().numpy(), score.double().cpu().numpy())) * 100


def upsample(h):
    """(N, g²) → (N, EVAL, EVAL)。"""
    g = int(round(h.shape[-1] ** 0.5))
    return F.interpolate(h.view(-1, 1, g, g).float(), size=(EVAL, EVAL), mode="bilinear", align_corners=False)[:, 0]


def score(z, gt, lab, keep=None) -> dict:
    """z (プロンプト数, N, g²) のロジット → 指標。softmax のヒートマップの平均が主、ロジットの平均も併記する。"""
    z = z.to(DEV).float()
    if keep is not None:
        z, gt, lab = z[:, keep], gt[keep], lab[keep]
    y = gt.flatten(1).any(1)
    h = z.softmax(-1).mean(0)
    r = pixel_metrics(upsample(h), gt, lab)
    r.update({f"{k}_logit": v for k, v in pixel_metrics(upsample(z.mean(0)), gt, lab).items()})
    r["img_presence"] = auroc(torch.stack([presence_score(q) for q in z]).mean(0), y)
    r["img_max"] = auroc(h.amax(-1), y)
    r["img_maxlogit"] = auroc(z.mean(0).amax(-1), y)
    return r


# ─── モデル ────────────────────────────────────────────────────────────────────

class Pilot:
    """MiniPilot (テキスト) と omni (画像)。omni はテキストの経路を変えないので 1 つのモデルで両方できる。"""

    def __init__(self, base_ckpt: str, omni_ckpt: str, sizes=(224, 448)):
        self.base = load_tiny(base_ckpt)
        ck = torch.load(omni_ckpt, map_location=DEV, weights_only=True)
        a, st = ck["args"], ck["omni_state"]
        self.ref_size = a["ref_size"]
        # 音声側の重みは使わないので、大きさだけ ckpt に合わせる
        n_mels = 4 * (st["aud_proj.weight"].shape[1] // a["audio_ch"])
        self.omni = OmniPromptPilot(self.base, ref_size=a["ref_size"], n_mels=n_mels, audio_ch=a["audio_ch"],
                                    img_stem=a.get("img_stem", "patch"), lora_rank=a.get("lora_rank", 0),
                                    img_gca=a.get("img_gca", False)).to(DEV)
        bad = [k for k in self.omni.load_state_dict(st, strict=False).missing_keys
               if (not k.startswith("base.") or ".experts." in k) and "_distill." not in k]
        assert not bad, bad[:5]
        assert self.omni.img_gca is None, "画像用の GCA を持つ omni には未対応"
        self.omni.eval()
        self.enc = {}
        for s in sizes:
            self.enc[s] = HeatmapPatchEncoder(self.base, size=s, levels=1).to(DEV).eval()

    def run(self, imgs, kv, pad):
        """画像 (N, 3, S, S)、プロンプト (P, L, d) → ロジット (P, N, g²)。"""
        e = self.enc[imgs.shape[-1]]
        self.base.img_size = imgs.shape[-1]
        out = []
        for x in imgs.split(64):
            low = e.coarse_lower(x.to(DEV))
            out.append(torch.stack([
                e.coarse_upper(low, kv[p:p + 1].expand(len(x), -1, -1),
                               None if pad is None else pad[p:p + 1].expand(len(x), -1))[1] for p in range(len(kv))]).cpu())
        return torch.cat(out, 1)

    @torch.no_grad()
    def text(self, imgs, texts):
        return self.run(imgs, *next(iter(self.enc.values())).encode_text(texts))

    @torch.no_grad()
    def image(self, imgs, refs, boxes):
        h_in, mask = self.omni.embed_image(refs.to(DEV), boxes.to(DEV))
        kv = self.base.connector(self.omni.encode(h_in, mask, "image"))
        return self.run(imgs, kv, (mask == 0) if self.base.gca_mask else None)


class Steer:
    def __init__(self, ckpt: str):
        from steervit.model import SteerViT
        self.m = SteerViT.from_pretrained(ckpt, device=DEV).eval()
        self.npt = self.m.vision_model.trunk.num_prefix_tokens

    @torch.no_grad()
    def text(self, imgs, texts):
        out = []
        for t in texts:
            out.append(torch.cat([self.m.lin_seg_head(self.m.forward(x.to(DEV), [t] * len(x))[:, self.npt:])
                                  .squeeze(-1).float().cpu() for x in imgs.split(64)]))
        return torch.stack(out)


# ─── 確認 ──────────────────────────────────────────────────────────────────────

def check(args, pilot, steer):
    from sklearn.metrics import precision_recall_curve, roc_auc_score
    cats = sorted(p.name for p in Path(args.root).iterdir() if p.is_dir())
    gts = [x[2] for c in cats for x in MVTec(args.root, c).items]
    n_img, gts = len(gts), [q for q in gts if q]                   # マスクの対応と、縮小で消える欠陥
    n_mask = len(gts)
    with ThreadPoolExecutor(12) as ex:
        lost = sum(ex.map(lambda q: not load_mask(q, EVAL).any(), gts))
    print(f"カテゴリ {len(cats)}  テスト画像 {n_img}  マスク {n_mask}  {EVAL}px で消えるマスク {lost}")
    ds = MVTec(args.root, "toothbrush")
    imgs, gt, lab = ds.load()
    texts = [q.format("toothbrush") for q in PROMPTS[:3]]
    # 指標: sklearn と、しきい値を総当たりした PRO
    z = pilot.text(imgs[224], texts)
    m = upsample(z[0].softmax(-1).to(DEV))[:, ::4, ::4]
    g, l4 = gt[:, ::4, ::4].to(DEV), torch.from_numpy(np.stack(
        [ndimage.label(x, EIGHT)[0] for x in gt[:, ::4, ::4].numpy()])).to(DEV)
    r = pixel_metrics(m, g, l4)
    mn, gn, ln = m.cpu().numpy(), g.cpu().numpy(), l4.cpu().numpy()
    pr, rc, _ = precision_recall_curve(gn.ravel(), mn.ravel())
    f1 = (2 * pr * rc / np.maximum(pr + rc, 1e-12)).max() * 100
    regs = [mn[i][ln[i] == k] for i in range(len(ln)) for k in range(1, ln[i].max() + 1)]
    ths = np.quantile(mn[~gn], np.linspace(1, 0.69, 4000))
    neg = np.sort(mn[~gn])
    fp = 1 - np.searchsorted(neg, ths, "left") / len(neg)
    pv = np.array([np.mean([(q >= t).mean() for q in regs]) for t in ths])
    x = np.linspace(0, FPR_LIMIT, 3001)
    pro = np.trapezoid(np.interp(x, np.r_[0, fp], np.r_[0, pv]), x) / FPR_LIMIT * 100
    print(f"AUROC {r['auroc']:.3f} / sklearn {roc_auc_score(gn.ravel(), mn.ravel()) * 100:.3f}   "
          f"F1max {r['f1max']:.3f} / sklearn {f1:.3f}   PRO {r['pro']:.3f} / 総当たり {pro:.3f}")
    const = pixel_metrics(torch.zeros_like(m), g, l4)
    perfect = pixel_metrics(g.float() + 0.01 * torch.rand_like(m), g, l4)
    print("一定のマップ", const, "  正解のマップ", perfect)
    # モデルの経路
    b, npt = pilot.base, pilot.base.vision_model.trunk.num_prefix_tokens
    with torch.no_grad():
        x = imgs[224][:8].to(DEV)
        ref = b.lin_seg_head(b(x, [texts[1]] * 8)[:, npt:]).squeeze(-1).float().cpu()
        print("MiniPilot 224 元の forward との差", float((ref - z[1, :8]).abs().max()))
        i, rd, rn, box = ds.reference(0, pilot.ref_size)
        a = pilot.omni.forward_image(x, rd[None].to(DEV).expand(8, -1, -1, -1), box[None].to(DEV).expand(8, -1)).float().cpu()
        print("omni 224 元の forward との差", float((a - pilot.image(imgs[224][:8], rd[None], box[None])[0]).abs().max()))
        h = steer.m.get_heatmaps(imgs[336][:8], [texts[0]] * 8)[:, 0].float()
        zz = steer.text(imgs[336][:8], texts[:1])[0].softmax(-1).to(DEV)
        q = F.interpolate(zz.view(-1, 1, 24, 24), size=(336, 336), mode="bilinear", align_corners=False)[:, 0]
        print("SteerViT 公式の get_heatmaps との相対差", float((h - q).abs().max() / h.max()))
    print("参照の例", ds.items[i][0], "bbox", box.tolist())


# ─── 本番 ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/data2/kato/dataset/MVTec")
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--omni-ckpt", default="./result/ckpts_omni_img20_conv224/best_image.pth")
    p.add_argument("--steervit-ckpt", default="./pretrained_weights/steervit_dinov2_base (1).pth")
    p.add_argument("--shots", type=int, default=10, help="画像プロンプトの参照を引き直す回数")
    p.add_argument("--out", default="./result/anomaly_mvtec")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    pilot, steer = Pilot(args.base_ckpt, args.omni_ckpt), Steer(args.steervit_ckpt)
    if args.check:
        return check(args, pilot, steer)

    os.makedirs(os.path.join(args.out, "logits"), exist_ok=True)
    cats = sorted(q.name for q in Path(args.root).iterdir() if q.is_dir())
    c = (torch.arange(28) + 0.5) / 28 - 0.5
    center = -(c[:, None] ** 2 + c[None] ** 2).flatten() * 8
    res = {}
    ex = ThreadPoolExecutor(1)                                     # 次のカテゴリの画像を GPU の計算と並行して読む
    dss = {c: MVTec(args.root, c) for c in cats}
    nxt = ex.submit(dss[cats[0]].load)
    for ci, cat in enumerate(cats):
        t0 = time.time()
        ds = dss[cat]
        imgs, gt, lab = nxt.result()
        if ci + 1 < len(cats):
            nxt = ex.submit(dss[cats[ci + 1]].load)
        gt, lab = gt.to(DEV), lab.to(DEV)
        name = cat.replace("_", " ")
        texts = [q.format(name) for q in PROMPTS] + [OBJECT.format(name)]
        save, r = {}, {"center": pixel_metrics(upsample(center.exp()[None].to(DEV)).expand(len(ds), -1, -1), gt, lab)}
        for tag, z in (("pilot224", pilot.text(imgs[224], texts)), ("pilot448", pilot.text(imgs[448], texts)),
                       ("steervit336", steer.text(imgs[336], texts))):
            save[tag] = z.half().numpy()
            r[f"{tag}/text1"], r[f"{tag}/text10"] = score(z[:1], gt, lab), score(z[:10], gt, lab)
            r[f"{tag}/object"] = score(z[10:], gt, lab)
        refs = [ds.reference(s, pilot.ref_size) for s in range(args.shots)]
        boxes = torch.stack([q[3] for q in refs])
        save["ref_idx"] = np.array([q[0] for q in refs])
        for size in (224, 448):
            for k, kind in ((1, "defect"), (2, "normal")):
                z = pilot.image(imgs[size], torch.stack([q[k] for q in refs]), boxes)
                save[f"omni{size}_{kind}"] = z.half().numpy()
                rs = []
                for s, q in enumerate(refs):
                    keep = torch.arange(len(ds), device=DEV) != q[0]
                    rs.append(score(z[s:s + 1].to(DEV), gt, lab, keep))
                r[f"omni{size}/{kind}"] = {m: float(np.mean([v[m] for v in rs])) for m in rs[0]}
                r[f"omni{size}/{kind}"]["shots"] = rs
        res[cat] = r
        np.savez(os.path.join(args.out, "logits", f"{cat}.npz"), **save)
        print(f"{cat:<11} n={len(ds):<4} {time.time() - t0:5.0f}s  PRO  " + "  ".join(
            f"{k} {v['pro']:.1f}" for k, v in r.items() if k != "center"), flush=True)

    keys = list(res[cats[0]])
    mean = {k: {m: float(np.mean([res[c][k][m] for c in cats])) for m in res[cats[0]][k] if m != "shots"} for k in keys}
    for k in keys:                                                 # 引き直しごとの 15 カテゴリ平均のばらつき
        if "shots" in res[cats[0]][k]:
            per = [np.mean([res[c][k]["shots"][s]["pro"] for c in cats]) for s in range(args.shots)]
            mean[k]["pro_std"] = float(np.std(per))
    json.dump({"args": vars(args), "prompts": PROMPTS, "mean": mean, "per_category": res},
              open(os.path.join(args.out, "result.json"), "w"), indent=1, ensure_ascii=False)
    cols = ["auroc", "pro", "f1max", "auroc_logit", "pro_logit", "f1max_logit", "img_presence", "img_max", "img_maxlogit"]
    print(f"\n{'平均 (15 カテゴリ)':<22}" + "".join(f"{c:>14}" for c in cols))
    for k in keys:
        print(f"{k:<24}" + "".join(f"{mean[k][c]:14.1f}" if c in mean[k] else f"{'-':>14}" for c in cols)
              + (f"   PRO の引き直し std {mean[k]['pro_std']:.1f}" if "pro_std" in mean[k] else ""))


if __name__ == "__main__":
    main()
