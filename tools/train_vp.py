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
      --base-ckpt ./result/ckpts_minipilot_presence/best_model.pth --presence-weight 0.5 \\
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
from model import VisualPromptPilot, presence_score  # noqa: E402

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
        # presence のネガ (tools/build_vp_neg.py): 画像 → 写っていないカテゴリ (この split に ref があるものだけ)
        #   neg_all_of_img は絞る前 (audio prompt はクリップのあるカテゴリで絞る)
        self.neg_of_img: dict[int, np.ndarray] = {}
        self.neg_all_of_img: dict[int, np.ndarray] = {}
        npz = os.path.join(d, "neg.npz")
        if os.path.exists(npz):
            # NpzFile は z[key] のたびに配列全体を展開し直す: 1 回だけ読む
            #   (ループ内で z["cats"][a:b] とすると、画像ごとに全体のコピーへのビューが残ってメモリが尽きる)
            with np.load(npz) as z:
                ids, off, cats = z["image_id"], z["off"], z["cats"]
            has_ref = np.array(sorted(self.refs_of_cat), dtype=np.int64)
            keep = np.isin(cats, has_ref)
            for k, iid in enumerate(ids.tolist()):
                s, e = off[k], off[k + 1]
                self.neg_all_of_img[iid] = cats[s:e]
                self.neg_of_img[iid] = cats[s:e][keep[s:e]]

    def pick_neg(self, i: int, rng: random.Random) -> tuple[int, int]:
        """target i の画像に写っていないカテゴリの ref → (ref の行, カテゴリ)。ネガがなければ (-1, -1)。"""
        c = self.neg_of_img.get(int(self.t_img[i]))
        if c is None or len(c) == 0:
            return -1, -1
        cat = int(c[rng.randrange(len(c))])
        cands = self.refs_of_cat[cat]
        return int(cands[rng.randrange(len(cands))]), cat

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
                 ref_mode: str = "full", ref_size: int = 112, with_neg: bool = False):
        self.c, self.fixed, self.seed, self.with_neg = cache, fixed_ref, seed, with_neg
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
        ref, box = self.prep_ref(j, rng)
        if not self.with_neg:
            return self.tf(img), ref, box, dist, i
        # presence のネガ: 同じ target 画像に、写っていないカテゴリの ref を入れる
        jn, cn = self.c.pick_neg(i, rng)
        ref_n, box_n = self.prep_ref(jn, rng) if jn >= 0 else (ref, box)
        return self.tf(img), ref, box, dist, i, ref_n, box_n, float(jn >= 0), cn

    def prep_ref(self, j: int, rng: random.Random) -> tuple:
        ref, box = self.load_ref(j)
        ref = self.ref_tf(ref)
        if not self.fixed and rng.random() < 0.5:
            ref = ref.flip(-1)
            box = torch.stack([1 - box[2], box[1], 1 - box[0], box[3]])
        return ref, box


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


def presence_loss(s_pos: torch.Tensor, s_neg: torch.Tensor, has_neg: torch.Tensor) -> torch.Tensor:
    """BCE(σ(s), y): ポジ (y=1) 全部 + ネガ (y=0、has_neg のものだけ) の平均。"""
    s = torch.cat([s_pos, s_neg]).float()
    y = torch.cat([torch.ones_like(s_pos), torch.zeros_like(s_neg)]).float()
    w = torch.cat([torch.ones_like(s_pos), has_neg]).float()
    return (F.binary_cross_entropy_with_logits(s, y, reduction="none") * w).sum() / w.sum()


def presence_metrics(s_pos: np.ndarray, s_neg: np.ndarray) -> dict:
    """ポジ / ネガの presence スコア → BCE、AUROC、s > 0 の正解率 (全体 / ポジ / ネガ)。"""
    from train import auroc
    s = torch.from_numpy(np.concatenate([s_pos, s_neg])).float()
    y = torch.cat([torch.ones(len(s_pos)), torch.zeros(len(s_neg))])
    return {"bce": float(F.binary_cross_entropy_with_logits(s, y)), "auroc": auroc(s_pos, s_neg),
            "acc": float(((s.numpy() > 0) == (y.numpy() == 1)).mean()),
            "acc_pos": float((s_pos > 0).mean()), "acc_neg": float((s_neg <= 0).mean()),
            "n_pos": len(s_pos), "n_neg": len(s_neg)}


@torch.no_grad()
def evaluate(model, loader, metrics: VPMetrics, presence_weight: float = 0.0) -> dict:
    """with_neg の loader なら presence も評価し、loss = heat の CE + presence_weight · BCE にする。"""
    model.eval()
    metrics.reset()
    tot, n = 0.0, 0
    s_pos, s_neg = [], []
    for b in loader:
        img, ref, box, dist, idx = b[:5]
        img, ref, box, dist = (t.to(DEVICE, non_blocking=True) for t in (img, ref, box, dist))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img, ref, box)
        logits = logits.float()
        tot += -(dist * F.log_softmax(logits, -1)).sum(-1).sum().item()
        n += len(img)
        metrics.update(logits.softmax(-1), idx)
        if len(b) > 5:
            ref_n, box_n, has_n = b[5].to(DEVICE), b[6].to(DEVICE), b[7].bool()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ln = model(img, ref_n, box_n).float()
            s_pos.append(presence_score(logits, model.base.presence_topk).cpu())
            s_neg.append(presence_score(ln, model.base.presence_topk).cpu()[has_n])
    r = {"heat_loss": tot / n, **metrics.result()}
    if s_pos:
        r["presence"] = presence_metrics(torch.cat(s_pos).numpy(), torch.cat(s_neg).numpy())
    r["loss"] = r["heat_loss"] + presence_weight * r.get("presence", {}).get("bce", 0.0)
    return r


@torch.no_grad()
def evaluate_text(base, loader, cache: VPCache, metrics: VPMetrics, presence_weight: float = 0.0) -> dict:
    """比較用: 同じ val target を MiniPilot のテキスト側 (プロンプト = カテゴリ名) で評価する。
    with_neg の loader ならネガ (写っていないカテゴリの名前) で presence も評価する。"""
    npre = base.vision_model.trunk.num_prefix_tokens
    base.eval()
    metrics.reset()
    tot, n = 0.0, 0
    s_pos, s_neg = [], []

    def text_logits(img, texts):
        f = base(img, texts)
        return base.lin_seg_head(f[:, npre:]).squeeze(-1).float()

    for b in loader:
        img, _, _, dist, idx = b[:5]
        img, dist = img.to(DEVICE, non_blocking=True), dist.to(DEVICE)
        texts = [cache.cat_names[int(cache.t_cat[i])] for i in idx.tolist()]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = text_logits(img, texts)
        heat = logits.softmax(-1)
        tot += -(dist * heat.clamp(min=1e-12).log()).sum(-1).sum().item()
        n += len(img)
        metrics.update(heat, idx)
        if len(b) > 5:
            has_n, cn = b[7].bool(), b[8].tolist()
            ntexts = [cache.cat_names[c] if c >= 0 else t for c, t in zip(cn, texts)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ln = text_logits(img, ntexts)
            s_pos.append(presence_score(logits, base.presence_topk).cpu())
            s_neg.append(presence_score(ln, base.presence_topk).cpu()[has_n])
    r = {"heat_loss": tot / n, **metrics.result()}
    if s_pos:
        r["presence"] = presence_metrics(torch.cat(s_pos).numpy(), torch.cat(s_neg).numpy())
    r["loss"] = r["heat_loss"] + presence_weight * r.get("presence", {}).get("bce", 0.0)
    return r


# ─── モデル ────────────────────────────────────────────────────────────────────

def build_model(args) -> VisualPromptPilot:
    from test import load_tiny
    base = load_tiny(args.base_ckpt)
    blocks = tuple(int(b) for b in args.ref_blocks.split(","))
    return VisualPromptPilot(base, encoder=args.encoder, d_vpe=args.d_vpe, n_tokens=args.n_tokens, n_null=args.n_null,
                             ref_blocks=blocks, savpe_c3=args.savpe_c3).to(DEVICE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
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
    p.add_argument("--presence-weight", type=float, default=0.0,
                   help=">0 で presence も学習: loss = CE + w · BCE(σ(log mean exp z), y)。ネガは tools/build_vp_neg.py")
    p.add_argument("--neg-ratio", type=float, default=0.5, help="バッチのポジ 1 件あたりのネガの件数")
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
    pw = args.presence_weight
    tr_ds = torch.utils.data.ConcatDataset(
        [VPDataset(VPCache(r, "train"), ref_mode=args.ref_mode, ref_size=args.ref_size, with_neg=pw > 0)
         for r in roots])
    if args.max_train:
        tr_ds = torch.utils.data.Subset(tr_ds, random.Random(0).sample(range(len(tr_ds)), args.max_train))
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                           pin_memory=True, drop_last=True, persistent_workers=False)
    vals = []   # (name, cache, loader, metrics)
    for name, r in zip(names, roots):
        vc = VPCache(r, "val")
        vd = VPDataset(vc, fixed_ref=True, seed=0, ref_mode=args.ref_mode, ref_size=args.ref_size,
                       with_neg=pw > 0 or (args.eval_only or args.text_baseline) and len(vc.neg_of_img) > 0)
        vals.append((name, vc, DataLoader(vd, batch_size=args.batch_size, shuffle=False,
                                          num_workers=args.num_workers, pin_memory=True), VPMetrics(vc)))

    def eval_all(fn) -> dict:
        """キャッシュごとに評価する。loss は各キャッシュの平均 (best_model の選択に使う)。"""
        res = {name: fn(vc, vl, vm) for name, vc, vl, vm in vals}
        return {"loss": float(np.mean([r["loss"] for r in res.values()])), "per_source": res}

    def fmt(r) -> str:
        def one(v):
            s = f"loss={v['loss']:.4f} PA={v['pa']:.2f} AHP={v['ahp']:.2f}"
            if "presence" in v:
                q = v["presence"]
                s += f" | bce={q['bce']:.4f} auroc={q['auroc']:.4f} acc={q['acc']:.4f}"
            return s
        return "  ".join(f"{k}: {one(v)}" for k, v in r["per_source"].items())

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
            res = eval_all(lambda vc, vl, vm: evaluate_text(model.base, vl, vc, vm, pw))
        else:
            res = eval_all(lambda vc, vl, vm: evaluate(model, vl, vm, pw))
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
        t0, run, run_p, n = time.time(), 0.0, 0.0, 0
        for step, b in enumerate(tr_loader, 1):
            img, ref, box, dist = (t.to(DEVICE, non_blocking=True) for t in b[:4])
            B = len(img)
            if pw > 0:
                # ネガ: バッチの先頭 neg_ratio·B 件の画像に、写っていないカテゴリの ref を入れたもの
                k = int(B * args.neg_ratio)
                ref_n, box_n, has_n = (t[:k].to(DEVICE, non_blocking=True) for t in b[5:8])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits_all = model(torch.cat([img, img[:k]]), torch.cat([ref, ref_n]),
                                       torch.cat([box, box_n]))
                logits_all = logits_all.float()
                logits = logits_all[:B]
                s = presence_score(logits_all, model.base.presence_topk)
                pres = presence_loss(s[:B], s[B:], has_n)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(img, ref, box)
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
        r = eval_all(lambda vc, vl, vm: evaluate(model, vl, vm, pw))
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
