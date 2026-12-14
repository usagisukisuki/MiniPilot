"""
train_vp.py - visual prompt 版 MiniPilot (model.VisualPromptPilot) の学習と評価

タスク: 参照画像の bbox で囲った物体と同じカテゴリの物体を、別の画像 (target) のヒートマップで示す。
  入力   : target 画像 (224px) + 参照画像 (224px) + 参照 bbox。参照は凍結 DINOv3 → bbox 内のパッチトークン (--encoder region)
  教師   : target のそのカテゴリの全インスタンスのマスク被覆率 (14×14) を正規化した分布 (soft CE)
  参照   : 学習時は epoch ごとに、同じカテゴリで target と別の画像の ref からランダムに選ぶ。
           val は target ごとに固定 (seed)。
  学習対象: vp_connector / vp_null / vp_gca / vp_seg_head (+ --encoder savpe なら savpe)。MiniPilot 本体は凍結
  評価   : PA  = argmax パッチの中心がそのカテゴリのどれかの GT bbox に入る割合
           AHP = そのカテゴリのどれかの GT bbox に重なるパッチのヒートマップ質量

使い方:
  bash tools/run_gpu0.sh tools/train_vp.py \\
      --base-ckpt ./result/ckpts_minipilot_steervit_distill_gcafix_deep6_h8_mlp_mask/best_model.pth \\
      --vp-cache /data2/kato/dataset/vp_cache_coco --img-cache /data2/kato/dataset/img_cache_224 \\
      --out ./result/ckpts_vp_region
  評価だけ: --eval-only --resume <ckpt>
  複数のキャッシュ: --vp-cache a,b,c (train はつなげて学習、val はキャッシュごとに評価し、
                    best_model は各キャッシュの val loss の平均で選ぶ)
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
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dataset as D  # noqa: E402
from model import VisualPromptPilot  # noqa: E402

DEVICE = "cuda"


# ─── キャッシュとデータセット ───────────────────────────────────────────────────

def patch_masks(boxes: np.ndarray, off: np.ndarray, grid: int) -> tuple[np.ndarray, np.ndarray]:
    """target ごとに (bbox と重なるパッチ, 中心が bbox に入るパッチ) の (T, grid*grid) bool を作る。"""
    T = len(off) - 1
    t = np.arange(grid, dtype=np.float32)
    p1, p2, pc = t / grid, (t + 1) / grid, (t + 0.5) / grid
    over = np.zeros((T, grid, grid), dtype=bool)
    cent = np.zeros((T, grid, grid), dtype=bool)
    for i in range(T):
        for x1, y1, x2, y2 in boxes[off[i]:off[i + 1]]:
            ox = (np.minimum(x2, p2) - np.maximum(x1, p1)) > 0
            oy = (np.minimum(y2, p2) - np.maximum(y1, p1)) > 0
            over[i] |= oy[:, None] & ox[None, :]
            cx = (pc >= x1) & (pc <= x2)
            cy = (pc >= y1) & (pc <= y2)
            cent[i] |= cy[:, None] & cx[None, :]
    return over.reshape(T, -1), cent.reshape(T, -1)


class VPCache:
    def __init__(self, root: str, split: str):
        d = os.path.join(root, split)
        self.root = d
        self.meta = json.load(open(os.path.join(root, "meta.json")))
        self.grid = self.meta["grid"]
        r = np.load(os.path.join(d, "refs.npz"))
        self.ref_img, self.ref_cat, self.ref_bbox = r["image_id"], r["cat_id"], r["bbox"]
        R = len(self.ref_img)
        t = np.load(os.path.join(d, "targets.npz"))
        self.t_img, self.t_cat = t["image_id"], t["cat_id"]
        self.box_off, self.boxes = t["box_off"], t["boxes"]
        T = len(self.t_img)
        self.cov = np.array(np.memmap(os.path.join(d, "cov.dat"), dtype="float16", mode="r",
                                      shape=(T, self.grid ** 2)))
        self.paths = json.load(open(os.path.join(d, "target_paths.json")))
        # ref の画像は必ずどれかの target の画像でもある (ref を持つ (画像, カテゴリ) は target になる)
        self.img_path = {int(i): p for i, p in zip(self.t_img, self.paths)}
        rp = os.path.join(d, "ref_paths.json")
        if os.path.exists(rp):
            self.img_path.update({int(k): v for k, v in json.load(open(rp)).items()})
        self.refs_of_cat: dict[int, np.ndarray] = {}
        order = np.argsort(self.ref_cat, kind="stable")
        cats, starts = np.unique(self.ref_cat[order], return_index=True)
        for c, s, e in zip(cats, starts, np.r_[starts[1:], R]):
            self.refs_of_cat[int(c)] = order[s:e]
        self.cat_names = {int(k): v for k, v in json.load(open(os.path.join(root, "categories.json"))).items()}

    def pick_ref(self, i: int, rng: random.Random) -> int:
        cands = self.refs_of_cat[int(self.t_cat[i])]
        for _ in range(20):
            j = int(cands[rng.randrange(len(cands))])
            if self.ref_img[j] != self.t_img[i]:
                return j
        return j


class VPDataset(Dataset):
    """(target 画像, 参照画像, 参照 bbox (相対 xyxy), 教師分布, target index)。
    fixed_ref=True なら target ごとに参照を固定する (val)。学習時は参照を 1/2 の確率で左右反転する。
    ref_mode: "full" = 参照画像の全体 (224px) + 画像内の bbox
              "crop" = tools/build_vp_crops.py の切り出し (ref_size px) + 切り出し内の bbox
              "crop_sq" = 同 --square (縦横比を保った正方形の切り出し)"""

    def __init__(self, cache: VPCache, img_size: int = 224, fixed_ref: bool = False, seed: int = 0,
                 ref_mode: str = "full", ref_size: int = 112):
        self.c, self.fixed, self.seed = cache, fixed_ref, seed
        self.tf = D._full_img_transform(img_size)
        self.ref_mode = ref_mode
        self.ref_tf = D._full_img_transform(ref_size)
        if ref_mode in ("crop", "crop_sq"):
            sq = "_sq" if ref_mode == "crop_sq" else ""
            self.crop_dir = os.path.join(cache.root, "crops" + sq)
            self.crop_box = np.load(os.path.join(cache.root, f"crop_box{sq}.npy"))
        elif ref_mode != "full":
            raise ValueError(f"ref_mode must be 'full', 'crop' or 'crop_sq', got {ref_mode!r}")

    def load_ref(self, j: int) -> tuple:
        """参照 j → (PIL 画像, 相対 xyxy の bbox (Tensor))。"""
        if self.ref_mode != "full":
            ref = Image.open(os.path.join(self.crop_dir, str(j // 1000), f"{j}.jpg")).convert("RGB")
            return ref, torch.from_numpy(self.crop_box[j].copy())
        ref, (W, H) = D._load_rgb(self.c.img_path[int(self.c.ref_img[j])])
        x1, y1, x2, y2 = self.c.ref_bbox[j]
        return ref, torch.tensor([max(0.0, x1) / W, max(0.0, y1) / H, min(W, x2) / W, min(H, y2) / H],
                                 dtype=torch.float32)

    def __len__(self):
        return len(self.c.t_img)

    def _rng(self, i: int) -> random.Random:
        return random.Random(self.seed * 1_000_003 + i) if self.fixed else \
            random.Random(torch.initial_seed() * 1_000_003 + i)

    def ref_index(self, i: int) -> int:
        return self.c.pick_ref(i, self._rng(i))

    def __getitem__(self, i):
        img, _ = D._load_rgb(self.c.paths[i])
        cov = torch.from_numpy(self.c.cov[i].astype(np.float32))
        dist = cov / cov.sum().clamp(min=1e-8)
        rng = self._rng(i)
        j = self.c.pick_ref(i, rng)
        ref, box = self.load_ref(j)
        ref = self.ref_tf(ref)
        if not self.fixed and rng.random() < 0.5:
            ref = ref.flip(-1)
            box = torch.stack([1 - box[2], box[1], 1 - box[0], box[3]])
        return self.tf(img), ref, box, dist, i


# ─── 評価 ──────────────────────────────────────────────────────────────────────

class VPMetrics:
    def __init__(self, cache: VPCache):
        over, cent = patch_masks(cache.boxes, cache.box_off, cache.grid)
        self.over, self.cent = torch.from_numpy(over), torch.from_numpy(cent)
        self.reset()

    def reset(self):
        self.pa, self.ahp, self.idx = [], [], []

    def update(self, heat: torch.Tensor, idx: torch.Tensor):
        heat, idx = heat.float().cpu(), idx.cpu()
        am = heat.argmax(-1)
        self.pa.append(self.cent[idx].gather(1, am[:, None]).squeeze(1).float())
        self.ahp.append((heat * self.over[idx].float()).sum(-1))
        self.idx.append(idx)

    def result(self) -> dict:
        pa, ahp = torch.cat(self.pa), torch.cat(self.ahp)
        return {"pa": pa.mean().item() * 100, "ahp": ahp.mean().item() * 100, "n": len(pa)}

    def per_sample(self) -> dict:
        return {"idx": torch.cat(self.idx).tolist(), "pa": torch.cat(self.pa).tolist(),
                "ahp": torch.cat(self.ahp).tolist()}


@torch.no_grad()
def evaluate(model, loader, metrics: VPMetrics) -> dict:
    model.eval()
    metrics.reset()
    tot, n = 0.0, 0
    for img, ref, box, dist, idx in loader:
        img, ref, box, dist = (t.to(DEVICE, non_blocking=True) for t in (img, ref, box, dist))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img, ref, box)
        logits = logits.float()
        tot += -(dist * F.log_softmax(logits, -1)).sum(-1).sum().item()
        n += len(img)
        metrics.update(logits.softmax(-1), idx)
    return {"loss": tot / n, **metrics.result()}


@torch.no_grad()
def evaluate_text(base, loader, cache: VPCache, metrics: VPMetrics) -> dict:
    """比較用: 同じ val target を MiniPilot のテキスト側 (プロンプト = カテゴリ名) で評価する。"""
    from test import tiny_heatmap
    base.eval()
    metrics.reset()
    tot, n = 0.0, 0
    for img, _, _, dist, idx in loader:
        img, dist = img.to(DEVICE, non_blocking=True), dist.to(DEVICE)
        texts = [cache.cat_names[int(cache.t_cat[i])] for i in idx.tolist()]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            heat = tiny_heatmap(base, img, texts)
        heat = heat.float()
        tot += -(dist * heat.clamp(min=1e-12).log()).sum(-1).sum().item()
        n += len(img)
        metrics.update(heat, idx)
    return {"loss": tot / n, **metrics.result()}


# ─── モデル ────────────────────────────────────────────────────────────────────

def build_model(args) -> VisualPromptPilot:
    from test import load_tiny
    base = load_tiny(args.base_ckpt)
    blocks = tuple(int(b) for b in args.ref_blocks.split(","))
    return VisualPromptPilot(base, encoder=args.encoder, d_vpe=args.d_vpe, n_tokens=args.n_tokens, n_null=args.n_null,
                             ref_blocks=blocks, savpe_c3=args.savpe_c3).to(DEVICE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_steervit_distill_gcafix_deep6_h8_mlp_mask/best_model.pth")
    p.add_argument("--vp-cache", default="/data2/kato/dataset/vp_cache_coco", help="カンマ区切りで複数可")
    p.add_argument("--img-cache", default="/data2/kato/dataset/img_cache_224")
    p.add_argument("--out", default="./result/ckpts_vp_yoloe")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--encoder", choices=["region", "savpe"], default="region",
                   help="region = bbox 内のパッチ特徴をそのまま key/value に / savpe = SAVPE で 1 ベクトルに")
    p.add_argument("--n-tokens", type=int, default=4, help="savpe のみ: VPE から作るトークン数")
    p.add_argument("--n-null", type=int, default=4)
    p.add_argument("--d-vpe", type=int, default=512, help="SAVPE の出力次元")
    p.add_argument("--savpe-c3", type=int, default=256, help="SAVPE の中間チャネル数")
    p.add_argument("--ref-blocks", default="3,7,11", help="SAVPE に入れる DINOv3 のブロック (参照画像側)")
    p.add_argument("--ref-mode", choices=["full", "crop", "crop_sq"], default="full",
                   help="full = 参照画像の全体 / crop = bbox の切り出し (tools/build_vp_crops.py)")
    p.add_argument("--ref-size", type=int, default=None, help="参照の入力解像度 (既定: full 224 / crop 112)")
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train", type=int, default=None, help="動作確認用")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--text-baseline", action="store_true", help="同じ val を MiniPilot のテキスト (カテゴリ名) で評価")
    p.add_argument("--resume", default=None, help="評価・再開するチェックポイント")
    args = p.parse_args()
    if args.ref_size is None:
        args.ref_size = 224 if args.ref_mode == "full" else 112

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    log_f = open(os.path.join(args.out, "logs", "train.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    if args.img_cache:
        D.set_image_cache(args.img_cache)
    roots = [r for r in args.vp_cache.split(",") if r]
    names = [os.path.basename(r.rstrip("/")).replace("vp_cache_", "") for r in roots]
    tr_ds = torch.utils.data.ConcatDataset(
        [VPDataset(VPCache(r, "train"), ref_mode=args.ref_mode, ref_size=args.ref_size) for r in roots])
    if args.max_train:
        tr_ds = torch.utils.data.Subset(tr_ds, random.Random(0).sample(range(len(tr_ds)), args.max_train))
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                           pin_memory=True, drop_last=True, persistent_workers=False)
    vals = []   # (name, cache, loader, metrics)
    for name, r in zip(names, roots):
        vc = VPCache(r, "val")
        vd = VPDataset(vc, fixed_ref=True, seed=0, ref_mode=args.ref_mode, ref_size=args.ref_size)
        vals.append((name, vc, DataLoader(vd, batch_size=args.batch_size, shuffle=False,
                                          num_workers=args.num_workers, pin_memory=True), VPMetrics(vc)))

    def eval_all(fn) -> dict:
        """キャッシュごとに評価する。loss は各キャッシュの平均 (best_model の選択に使う)。"""
        res = {name: fn(vc, vl, vm) for name, vc, vl, vm in vals}
        return {"loss": float(np.mean([r["loss"] for r in res.values()])), "per_source": res}

    def fmt(r) -> str:
        return "  ".join(f"{k}: loss={v['loss']:.4f} PA={v['pa']:.2f} AHP={v['ahp']:.2f}"
                         for k, v in r["per_source"].items())

    def dump(prefix):
        for name, _, _, vm in vals:
            json.dump({**res["per_source"][name], "per_sample": vm.per_sample()},
                      open(os.path.join(args.out, "logs", f"{prefix}_{name}.json"), "w"))

    model = build_model(args)
    params = [q for q in model.parameters() if q.requires_grad]
    log(f"Args: {json.dumps(vars(args))}")
    log(f"train targets={len(tr_ds):,} ({', '.join(f'{n}={len(d):,}' for n, d in zip(names, tr_ds.datasets)) if hasattr(tr_ds, 'datasets') else ''})  "
        f"val targets={', '.join(f'{n}={len(vl.dataset):,}' for n, _, vl, _ in vals)}  "
        f"trainable={sum(q.numel() for q in params):,}")

    start_epoch, best = 1, math.inf
    if args.resume:
        ck = torch.load(args.resume, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ck["vp_state"], strict=False)
        start_epoch, best = ck.get("epoch", 0) + 1, ck.get("best_val", math.inf)
        log(f"resume: {args.resume} (epoch {ck.get('epoch')})")

    if args.text_baseline or args.eval_only:
        if args.text_baseline:
            res = eval_all(lambda vc, vl, vm: evaluate_text(model.base, vl, vc, vm))
        else:
            res = eval_all(lambda vc, vl, vm: evaluate(model, vl, vm))
        log(f"[{'text baseline' if args.text_baseline else 'eval'}] mean loss={res['loss']:.4f}  {fmt(res)}")
        dump("eval_text" if args.text_baseline else "eval_vp")
        return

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
    if args.resume and "opt_state" in ck:
        opt.load_state_dict(ck["opt_state"])
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for step, (img, ref, box, dist, _) in enumerate(tr_loader, 1):
            img, ref, box, dist = (t.to(DEVICE, non_blocking=True) for t in (img, ref, box, dist))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(img, ref, box)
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
        r = eval_all(lambda vc, vl, vm: evaluate(model, vl, vm))
        gates = {k: round(m.gate.tanh().item(), 3) for k, m in model.vp_gca.items()} \
            if isinstance(model.vp_gca, torch.nn.ModuleDict) else {}
        log(f"[{epoch:3d}/{args.epochs}] train={run / n:.4f}  val={r['loss']:.4f}  {fmt(r)}  "
            f"lr={sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s  gates={gates}")
        history.append({"epoch": epoch, "train_loss": run / n, **r})
        json.dump(history, open(hist_path, "w"), indent=2)
        ck = {"vp_state": model.trainable_state_dict(), "args": vars(args), "epoch": epoch,
              "val": r, "best_val": min(best, r["loss"]), "opt_state": opt.state_dict()}
        torch.save(ck, os.path.join(args.out, "last.pth"))
        if r["loss"] < best:
            best = r["loss"]
            torch.save(ck, os.path.join(args.out, "best_model.pth"))
            log(f"  -> best checkpoint (val_loss={best:.4f})")


if __name__ == "__main__":
    main()
