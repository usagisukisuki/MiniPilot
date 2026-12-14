"""
train_ap.py - audio prompt 版 MiniPilot (model.AudioPromptPilot) の学習と評価

タスク: 音声クリップ (FSD50K) のカテゴリの物体を、画像 (COCO / LVIS の target) のヒートマップで示す。
  入力   : target 画像 (224px) + 音声トークン列 (凍結 mn10_as、tools/precompute_audio.py で事前計算)
  教師   : target のそのカテゴリの全インスタンスのマスク被覆率 (14×14) を正規化した分布 (soft CE、VP と同じ)
  学習   : 1 サンプル = カテゴリを n_targets^--cat-power に比例して選ぶ → そのカテゴリの target と train クリップを
           一様に選ぶ (person が target・クリップとも大半を占めるため)。1 epoch = --epoch-size サンプル
  val    : val target ごとに dev の val クリップを 1 本固定 (seed)。best_model はカテゴリ平均の val loss で選ぶ
  eval   : 同じ val target に eval クリップ (FSD50K eval) を 1 本固定。--eval-only で best_model を評価する
  指標   : PA / AHP (VP と同じ) を target 平均とカテゴリ平均 (macro) で出す

使い方:
  bash tools/run_gpu0.sh tools/train_ap.py --out ./result/ckpts_ap_mn10
  評価だけ (eval クリップ): --eval-only --resume <ckpt>
  テキストとの比較 (プロンプト = カテゴリ名): --text-baseline
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from model import AudioPromptPilot  # noqa: E402
from train_vp import VPCache, patch_masks  # noqa: E402

DEVICE = "cuda"


# ─── キャッシュとデータセット ───────────────────────────────────────────────────

class APCache:
    def __init__(self, root: str):
        self.root = root
        self.meta = json.load(open(os.path.join(root, "meta.json")))
        self.cats = json.load(open(os.path.join(root, "categories.json")))
        self.names = [c["name"] for c in self.cats]
        clips = json.load(open(os.path.join(root, "clips.json")))
        self.clip_cat = np.array([c["cat"] for c in clips], dtype=np.int64)
        self.clip_split = np.array([c["split"] for c in clips])
        self.tok = np.memmap(os.path.join(root, "tok.dat"), dtype="float16", mode="r",
                             shape=(len(clips), self.meta["max_tok"], self.meta["d_tok"]))
        self.tok_len = np.load(os.path.join(root, "tok_len.npy")).astype(np.int64)
        self.vp = {(si, sp): VPCache(r, sp) for si, r in enumerate(self.meta["sources"].values())
                   for sp in ("train", "val")}

    def clips_of(self, split: str) -> dict[int, np.ndarray]:
        idx = np.flatnonzero(self.clip_split == split)
        return {c: idx[self.clip_cat[idx] == c] for c in range(len(self.cats))}

    def targets(self, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = np.load(os.path.join(self.root, f"targets_{split}.npz"))
        return t["src"].astype(np.int64), t["idx"], t["cat"].astype(np.int64)


class APDataset(Dataset):
    """(target 画像, 音声トークン (max_tok, d), トークン数, 教師分布, サンプル番号)。
    train: サンプルごとにカテゴリ → target → クリップをランダムに選ぶ (len = epoch_size)。
    val / eval: target ごとにクリップを固定 (clip_split のクリップから seed で選ぶ)。"""

    def __init__(self, c: APCache, split: str, clip_split: str, epoch_size: int | None = None,
                 cat_power: float = 0.5, seed: int = 0, img_size: int = 224, crop_min: float = 1.0):
        self.c, self.split, self.seed, self.crop_min = c, split, seed, crop_min
        self.src, self.idx, self.cat = c.targets(split)
        self.clips = c.clips_of(clip_split)
        self.train = epoch_size is not None
        self.n = epoch_size if self.train else len(self.idx)
        self.tf = D._full_img_transform(img_size)
        self.t_of_cat = {k: np.flatnonzero(self.cat == k) for k in range(len(c.cats))}
        n_t = np.array([len(self.t_of_cat[k]) for k in range(len(c.cats))], dtype=np.float64)
        self.cat_p = n_t ** cat_power / (n_t ** cat_power).sum()
        if not self.train:
            rng = np.random.default_rng(seed)
            self.fixed_clip = np.array([rng.choice(self.clips[k]) for k in self.cat])

    def __len__(self):
        return self.n

    def pick(self, i: int) -> tuple[int, int]:
        """→ (target の行, クリップの行)。"""
        if not self.train:
            return i, int(self.fixed_clip[i])
        rng = np.random.default_rng((torch.initial_seed() * 1_000_003 + i) % 2 ** 63)
        k = rng.choice(len(self.cat_p), p=self.cat_p)
        return int(rng.choice(self.t_of_cat[k])), int(rng.choice(self.clips[k]))

    def __getitem__(self, i):
        t, j = self.pick(i)
        vc = self.c.vp[(int(self.src[t]), self.split)]
        ti = int(self.idx[t])
        img, _ = D._load_rgb(vc.paths[ti])
        cov = torch.from_numpy(vc.cov[ti].astype(np.float32))
        dist = cov / cov.sum().clamp(min=1e-8)
        tok = np.asarray(self.c.tok[j], dtype=np.float32)
        n = int(self.c.tok_len[j])
        if self.train and self.crop_min < 1.0 and n > 2:
            # 時間方向のランダムな区間 (長さ = 元の crop_min〜1 倍、最低 2 トークン) だけを使う
            rng = np.random.default_rng((torch.initial_seed() * 1_000_003 + i + 7) % 2 ** 63)
            m = int(rng.integers(max(2, math.ceil(n * self.crop_min)), n + 1))
            s = int(rng.integers(0, n - m + 1))
            tok = np.concatenate([tok[s:s + m], np.zeros_like(tok[m:])])
            n = m
        return self.tf(img), torch.from_numpy(tok), n, dist, t


# ─── 評価 ──────────────────────────────────────────────────────────────────────

class APMetrics:
    def __init__(self, ds: APDataset):
        g = next(iter(ds.c.vp.values())).grid
        over = np.zeros((len(ds.idx), g * g), dtype=bool)
        cent = np.zeros_like(over)
        for si in np.unique(ds.src):
            vc = ds.c.vp[(int(si), ds.split)]
            o, ce = patch_masks(vc.boxes, vc.box_off, vc.grid)
            m = ds.src == si
            over[m], cent[m] = o[ds.idx[m]], ce[ds.idx[m]]
        self.over, self.cent = torch.from_numpy(over), torch.from_numpy(cent)
        self.cat = torch.from_numpy(ds.cat)
        self.names = ds.c.names
        self.reset()

    def reset(self):
        self.pa, self.ahp, self.loss, self.idx = [], [], [], []

    def update(self, heat: torch.Tensor, loss: torch.Tensor, idx: torch.Tensor):
        heat, idx = heat.float().cpu(), idx.cpu()
        am = heat.argmax(-1)
        self.pa.append(self.cent[idx].gather(1, am[:, None]).squeeze(1).float())
        self.ahp.append((heat * self.over[idx].float()).sum(-1))
        self.loss.append(loss.float().cpu())
        self.idx.append(idx)

    def result(self) -> dict:
        pa, ahp, loss, idx = (torch.cat(x) for x in (self.pa, self.ahp, self.loss, self.idx))
        cat = self.cat[idx]
        per_cat = {}
        for k in cat.unique().tolist():
            m = cat == k
            per_cat[self.names[k]] = {"pa": pa[m].mean().item() * 100, "ahp": ahp[m].mean().item() * 100,
                                      "loss": loss[m].mean().item(), "n": int(m.sum())}
        mac = lambda key: float(np.mean([v[key] for v in per_cat.values()]))  # noqa: E731
        return {"loss": mac("loss"), "loss_micro": loss.mean().item(),
                "pa": pa.mean().item() * 100, "ahp": ahp.mean().item() * 100,
                "pa_macro": mac("pa"), "ahp_macro": mac("ahp"), "n": len(pa), "per_cat": per_cat}

    def per_sample(self) -> dict:
        return {"idx": torch.cat(self.idx).tolist(), "pa": torch.cat(self.pa).tolist(),
                "ahp": torch.cat(self.ahp).tolist()}


@torch.no_grad()
def evaluate(model, loader, metrics: APMetrics) -> dict:
    model.eval()
    metrics.reset()
    for img, tok, tlen, dist, idx in loader:
        img, tok, tlen, dist = (t.to(DEVICE, non_blocking=True) for t in (img, tok, tlen, dist))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img, tok, tlen)
        logp = F.log_softmax(logits.float(), -1)
        metrics.update(logp.exp(), -(dist * logp).sum(-1), idx)
    return metrics.result()


@torch.no_grad()
def evaluate_text(base, loader, names: list, cat: np.ndarray, metrics: APMetrics) -> dict:
    """比較用: 同じ val target を MiniPilot のテキスト側 (プロンプト = カテゴリ名) で評価する。"""
    from test import tiny_heatmap
    base.eval()
    metrics.reset()
    for img, _, _, dist, idx in loader:
        img, dist = img.to(DEVICE, non_blocking=True), dist.to(DEVICE)
        texts = [names[int(cat[i])] for i in idx.tolist()]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            heat = tiny_heatmap(base, img, texts).float()
        metrics.update(heat, -(dist * heat.clamp(min=1e-12).log()).sum(-1), idx)
    return metrics.result()


def fmt(r: dict) -> str:
    return (f"loss={r['loss']:.4f}  PA={r['pa']:.2f} AHP={r['ahp']:.2f}  "
            f"macro PA={r['pa_macro']:.2f} AHP={r['ahp_macro']:.2f}")


# ─── 学習 ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_steervit_distill_gcafix_deep6_h8_mlp_mask/best_model.pth")
    p.add_argument("--ap-cache", default="/data2/kato/dataset/ap_cache_fsd50k")
    p.add_argument("--img-cache", default="/data2/kato/dataset/img_cache_224")
    p.add_argument("--out", default="./result/ckpts_ap_mn10")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--epoch-size", type=int, default=120_000)
    p.add_argument("--cat-power", type=float, default=0.5, help="カテゴリを選ぶ確率 ∝ target 数^cat_power")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--n-null", type=int, default=4)
    p.add_argument("--crop-min", type=float, default=1.0,
                   help="学習時に音声トークン列から切り出す区間の最短長 (元の長さに対する割合)。1.0 = 切り出さない")
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-only", action="store_true", help="eval クリップ (FSD50K eval) で評価する")
    p.add_argument("--text-baseline", action="store_true", help="同じ val target をカテゴリ名のテキストで評価")
    p.add_argument("--resume", default=None, help="評価・再開するチェックポイント")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    log_path = os.path.join(args.out, "logs", "train.log")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    if args.img_cache:
        D.set_image_cache(args.img_cache)
    cache = APCache(args.ap_cache)

    def loader(ds, shuffle):
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.num_workers,
                          pin_memory=True, drop_last=shuffle)

    va_ds = APDataset(cache, "val", "val", seed=0)
    va_loader, va_metrics = loader(va_ds, False), APMetrics(va_ds)

    from test import load_tiny
    base = load_tiny(args.base_ckpt)
    model = AudioPromptPilot(base, d_audio=cache.meta["d_tok"], n_null=args.n_null).to(DEVICE)
    params = [q for q in model.parameters() if q.requires_grad]
    log(f"Args: {json.dumps(vars(args))}")
    log(f"categories={len(cache.cats)}  val targets={len(va_ds):,}  trainable={sum(q.numel() for q in params):,}")

    def dump(name, res, metrics):
        json.dump({**res, "per_sample": metrics.per_sample()},
                  open(os.path.join(args.out, "logs", f"{name}.json"), "w"), indent=1)

    if args.text_baseline:
        r = evaluate_text(model.base, va_loader, cache.names, va_ds.cat, va_metrics)
        log(f"[text baseline] {fmt(r)}")
        dump("eval_text", r, va_metrics)
        return

    start_epoch, best, ck = 1, math.inf, None
    if args.resume:
        ck = torch.load(args.resume, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ck["ap_state"], strict=False)
        start_epoch, best = ck.get("epoch", 0) + 1, ck.get("best_val", math.inf)
        log(f"resume: {args.resume} (epoch {ck.get('epoch')})")

    if args.eval_only:
        for name, clip_split in (("val", "val"), ("eval", "eval")):
            ds = APDataset(cache, "val", clip_split, seed=0)
            m = APMetrics(ds)
            r = evaluate(model, loader(ds, False), m)
            log(f"[{name} clips] {fmt(r)}")
            dump(f"eval_ap_{name}", r, m)
        return

    tr_ds = APDataset(cache, "train", "train", epoch_size=args.epoch_size, cat_power=args.cat_power,
                      crop_min=args.crop_min)
    tr_loader = loader(tr_ds, True)
    log(f"train targets={len(tr_ds.idx):,}  epoch={len(tr_ds):,} samples  "
        f"cat p: {', '.join(f'{n}={q:.3f}' for n, q in zip(cache.names, tr_ds.cat_p))}")

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(tr_loader)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup_steps)
        * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))))
    for _ in range((start_epoch - 1) * steps_per_epoch):
        sched.step()
    hist_path = os.path.join(args.out, "history.json")
    history = [h for h in json.load(open(hist_path)) if h["epoch"] < start_epoch] \
        if args.resume and os.path.exists(hist_path) else []
    if ck is not None and "opt_state" in ck:
        opt.load_state_dict(ck["opt_state"])

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for step, (img, tok, tlen, dist, _) in enumerate(tr_loader, 1):
            img, tok, tlen, dist = (t.to(DEVICE, non_blocking=True) for t in (img, tok, tlen, dist))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(img, tok, tlen)
            loss = -(dist * F.log_softmax(logits.float(), -1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            run += loss.item() * len(img)
            n += len(img)
            if step % 100 == 0:
                print(f"  [train] {step}/{steps_per_epoch}  loss={run / n:.4f}  {time.time() - t0:.0f}s", flush=True)
        r = evaluate(model, va_loader, va_metrics)
        gates = {k: round(m.gate.tanh().item(), 3) for k, m in model.ap_gca.items()}
        log(f"[{epoch:3d}/{args.epochs}] train={run / n:.4f}  val {fmt(r)}  "
            f"lr={sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s  gates={gates}")
        history.append({"epoch": epoch, "train_loss": run / n, **{k: v for k, v in r.items() if k != "per_cat"}})
        json.dump(history, open(hist_path, "w"), indent=2)
        ck = {"ap_state": model.trainable_state_dict(), "args": vars(args), "epoch": epoch,
              "val": r, "best_val": min(best, r["loss"]), "opt_state": opt.state_dict()}
        torch.save(ck, os.path.join(args.out, "last.pth"))
        if r["loss"] < best:
            best = r["loss"]
            torch.save(ck, os.path.join(args.out, "best_model.pth"))
            log(f"  -> best checkpoint (val_loss={best:.4f})")


if __name__ == "__main__":
    main()
