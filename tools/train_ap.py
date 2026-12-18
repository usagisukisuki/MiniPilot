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
from model import AudioPromptPilot, presence_score  # noqa: E402
from train_vp import VPCache, patch_masks, presence_loss, presence_metrics  # noqa: E402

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
        # (source 番号, そのキャッシュのカテゴリ ID) → 音声のカテゴリ番号
        src_idx = {s: si for si, s in enumerate(self.meta["sources"])}
        self.cat_of_src = {(src_idx[c["source"]], int(c["cat_id"])): k for k, c in enumerate(self.cats)}

    def neg_cats(self, split: str, image_id: int) -> list[int]:
        """その画像に写っていない音声カテゴリ。LVIS の画像は COCO の画像なので、どの source の
        ネガ一覧 (tools/build_vp_neg.py) も同じ画像 ID で引ける。"""
        out = set()
        for (si, sp), vc in self.vp.items():
            if sp != split:
                continue
            for c in vc.neg_all_of_img.get(image_id, ()):
                k = self.cat_of_src.get((si, int(c)))
                if k is not None:
                    out.add(k)
        return sorted(out)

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
                 cat_power: float = 0.5, seed: int = 0, img_size: int = 224, crop_min: float = 1.0,
                 with_neg: bool = False):
        self.c, self.split, self.seed, self.crop_min, self.with_neg = c, split, seed, crop_min, with_neg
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
        tok, n = self.load_tok(j, i, 7)
        if not self.with_neg:
            return self.tf(img), tok, n, dist, t
        # presence のネガ: 同じ画像に、写っていないカテゴリのクリップを入れる
        seed = self.seed * 1_000_003 + i if not self.train else torch.initial_seed() * 1_000_003 + i + 11
        rng = np.random.default_rng(seed % 2 ** 63)
        cands = [k for k in self.c.neg_cats(self.split, int(vc.t_img[ti])) if len(self.clips[k])]
        if cands:
            kn = int(cands[rng.integers(len(cands))])
            tok_n, n_n = self.load_tok(int(rng.choice(self.clips[kn])), i, 13)
        else:
            kn, tok_n, n_n = -1, tok, n
        return self.tf(img), tok, n, dist, t, tok_n, n_n, float(kn >= 0), kn

    def load_tok(self, j: int, i: int, salt: int) -> tuple[torch.Tensor, int]:
        tok = np.asarray(self.c.tok[j], dtype=np.float32)
        n = int(self.c.tok_len[j])
        if self.train and self.crop_min < 1.0 and n > 2:
            # 時間方向のランダムな区間 (長さ = 元の crop_min〜1 倍、最低 2 トークン) だけを使う
            rng = np.random.default_rng((torch.initial_seed() * 1_000_003 + i + salt) % 2 ** 63)
            m = int(rng.integers(max(2, math.ceil(n * self.crop_min)), n + 1))
            s = int(rng.integers(0, n - m + 1))
            tok = np.concatenate([tok[s:s + m], np.zeros_like(tok[m:])])
            n = m
        return torch.from_numpy(tok), n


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


def _with_presence(r: dict, s_pos: list, s_neg: list, presence_weight: float) -> dict:
    """heat の loss (カテゴリ平均) を heat_loss に移し、presence があれば loss = heat_loss + w · BCE にする。"""
    r["heat_loss"] = r["loss"]
    if s_pos:
        r["presence"] = presence_metrics(torch.cat(s_pos).numpy(), torch.cat(s_neg).numpy())
    r["loss"] = r["heat_loss"] + presence_weight * r.get("presence", {}).get("bce", 0.0)
    return r


@torch.no_grad()
def evaluate(model, loader, metrics: APMetrics, presence_weight: float = 0.0) -> dict:
    model.eval()
    metrics.reset()
    s_pos, s_neg = [], []
    for b in loader:
        img, tok, tlen, dist, idx = b[:5]
        img, tok, tlen, dist = (t.to(DEVICE, non_blocking=True) for t in (img, tok, tlen, dist))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img, tok, tlen)
        logp = F.log_softmax(logits.float(), -1)
        metrics.update(logp.exp(), -(dist * logp).sum(-1), idx)
        if len(b) > 5:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ln = model(img, b[5].to(DEVICE), b[6].to(DEVICE)).float()
            s_pos.append(presence_score(logits.float(), model.base.presence_topk).cpu())
            s_neg.append(presence_score(ln, model.base.presence_topk).cpu()[b[7].bool()])
    return _with_presence(metrics.result(), s_pos, s_neg, presence_weight)


@torch.no_grad()
def evaluate_text(base, loader, names: list, cat: np.ndarray, metrics: APMetrics,
                  presence_weight: float = 0.0) -> dict:
    """比較用: 同じ val target を MiniPilot のテキスト側 (プロンプト = カテゴリ名) で評価する。
    with_neg の loader ならネガ (写っていないカテゴリの名前) で presence も評価する。"""
    npre = base.vision_model.trunk.num_prefix_tokens
    base.eval()
    metrics.reset()
    s_pos, s_neg = [], []

    def text_logits(img, texts):
        f = base(img, texts)
        return base.lin_seg_head(f[:, npre:]).squeeze(-1).float()

    for b in loader:
        img, _, _, dist, idx = b[:5]
        img, dist = img.to(DEVICE, non_blocking=True), dist.to(DEVICE)
        texts = [names[int(cat[i])] for i in idx.tolist()]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = text_logits(img, texts)
        heat = logits.softmax(-1)
        metrics.update(heat, -(dist * heat.clamp(min=1e-12).log()).sum(-1), idx)
        if len(b) > 5:
            ntexts = [names[k] if k >= 0 else t for k, t in zip(b[8].tolist(), texts)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ln = text_logits(img, ntexts)
            s_pos.append(presence_score(logits, base.presence_topk).cpu())
            s_neg.append(presence_score(ln, base.presence_topk).cpu()[b[7].bool()])
    return _with_presence(metrics.result(), s_pos, s_neg, presence_weight)


def fmt(r: dict) -> str:
    s = (f"loss={r['loss']:.4f}  PA={r['pa']:.2f} AHP={r['ahp']:.2f}  "
         f"macro PA={r['pa_macro']:.2f} AHP={r['ahp_macro']:.2f}")
    if "presence" in r:
        q = r["presence"]
        s += f"  | bce={q['bce']:.4f} auroc={q['auroc']:.4f} acc={q['acc']:.4f}"
    return s


# ─── 学習 ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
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
    p.add_argument("--presence-weight", type=float, default=0.0,
                   help=">0 で presence も学習: loss = CE + w · BCE(σ(log mean exp z), y)。ネガは tools/build_vp_neg.py")
    p.add_argument("--neg-ratio", type=float, default=0.5, help="バッチのポジ 1 件あたりのネガの件数")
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

    pw = args.presence_weight
    has_neg = any(len(vc.neg_all_of_img) for vc in cache.vp.values())
    va_ds = APDataset(cache, "val", "val", seed=0, with_neg=pw > 0 or (args.eval_only or args.text_baseline) and has_neg)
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
        r = evaluate_text(model.base, va_loader, cache.names, va_ds.cat, va_metrics, pw)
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
            ds = APDataset(cache, "val", clip_split, seed=0, with_neg=has_neg)
            m = APMetrics(ds)
            r = evaluate(model, loader(ds, False), m, pw)
            log(f"[{name} clips] {fmt(r)}")
            dump(f"eval_ap_{name}", r, m)
        return

    tr_ds = APDataset(cache, "train", "train", epoch_size=args.epoch_size, cat_power=args.cat_power,
                      crop_min=args.crop_min, with_neg=pw > 0)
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
        t0, run, run_p, n = time.time(), 0.0, 0.0, 0
        for step, b in enumerate(tr_loader, 1):
            img, tok, tlen, dist = (t.to(DEVICE, non_blocking=True) for t in b[:4])
            B = len(img)
            if pw > 0:
                # ネガ: バッチの先頭 neg_ratio·B 件の画像に、写っていないカテゴリのクリップを入れたもの
                k = int(B * args.neg_ratio)
                tok_n, tlen_n, has_n = (t[:k].to(DEVICE, non_blocking=True) for t in b[5:8])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits_all = model(torch.cat([img, img[:k]]), torch.cat([tok, tok_n]),
                                       torch.cat([tlen, tlen_n]))
                logits_all = logits_all.float()
                logits = logits_all[:B]
                s = presence_score(logits_all, model.base.presence_topk)
                pres = presence_loss(s[:B], s[B:], has_n)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(img, tok, tlen)
                pres = torch.zeros((), device=DEVICE)
            heat = -(dist * F.log_softmax(logits.float(), -1)).sum(-1).mean()
            loss = heat + pw * pres
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            run += heat.item() * B
            run_p += pres.item() * B
            n += B
            if step % 100 == 0:
                print(f"  [train] {step}/{steps_per_epoch}  loss={run / n:.4f}"
                      + (f"  pres={run_p / n:.4f}" if pw > 0 else "") + f"  {time.time() - t0:.0f}s", flush=True)
        r = evaluate(model, va_loader, va_metrics, pw)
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
