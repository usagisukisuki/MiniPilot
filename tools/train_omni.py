"""
train_omni.py - OmniPromptPilot (MiniLM に画像パッチと音声を入れる MiniPilot) を学習する

モデルは model.OmniPromptPilot。MiniPilot (presence 版) は凍結し、MiniLM の出力をテキスト用の connector → GCA →
lin_seg_head にそのまま通す。学習するのは画像 / 音声の stem と MiniLM の FFN の複製 (モダリティごと) など。

1 step = 画像プロンプトのバッチ (VP キャッシュ、参照は bbox の切り出し) + 音声プロンプトのバッチ (AP キャッシュ、
log-mel は tools/precompute_mel.py)。モダリティごとに backward して勾配を足す。損失 (モダリティごと):
  heat   教師ヒートマップとの soft CE (VP / AP と同じ教師)
  pres   presence の BCE (同じ画像に写っていないカテゴリのプロンプトをネガに)          × --presence-weight
  align  1 − cos(プロンプトの文埋め込み, カテゴリ名の MiniLM 文埋め込み) (OmniDeBERTa の L_cos) × --align-weight
  dist   教師特徴の蒸留 (OmniDeBERTa §4.1 の教師特徴の予測に相当)                       × --distill-weight
         画像: MiniLM の画像トークン → 凍結 DINOv3 の参照のパッチ特徴 (1 − cos)
         音声: MiniLM の音声トークンを 320 ms ごとに平均 → mn10 のトークン (1 − cos、時間を揃える)
音声は学習時に時間方向のランダムな区間 (--crop-min、始まりは 320 ms の倍数) と SpecAugment 風のマスクをかける。

チェックポイント: best_model = val loss (VP のキャッシュごとの平均 + AP) が最小、best_image = VP の val loss が最小、
best_audio = AP の val loss が最小。--eval-only は --resume (画像・音声とも) か、--resume-image / --resume-audio を使う。

使い方:
  bash tools/run_gpu0.sh tools/precompute_mel.py
  bash tools/run_gpu0.sh tools/train_omni.py --out ./result/ckpts_omni
  bash tools/run_gpu0.sh tools/train_omni.py --resume ./result/ckpts_omni/best_model.pth --eval-only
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
from torch.utils.data import DataLoader, RandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from model import OmniPromptPilot, _PromptView, presence_score  # noqa: E402
from train_ap import APCache, APDataset, APMetrics  # noqa: E402
from train_ap import evaluate as evaluate_ap  # noqa: E402
from train_vp import VPCache, VPDataset, VPMetrics, presence_loss  # noqa: E402
from train_vp import evaluate as evaluate_vp  # noqa: E402

DEVICE = "cuda"


class MelDataset(APDataset):
    """APDataset の音声を mn10 のトークンから log-mel (tools/precompute_mel.py) に替えたもの。"""

    def __init__(self, c: APCache, *a, spec_aug: bool = False, with_teacher: bool = False, **kw):
        super().__init__(c, *a, **kw)
        mm = json.load(open(os.path.join(c.root, "mel_meta.json")))
        self.max_frames, self.n_mels = mm["max_frames"], mm["n_mels"]
        self.mel = np.memmap(os.path.join(c.root, "mel.dat"), dtype="float16", mode="r",
                             shape=(len(c.clip_cat), self.max_frames, self.n_mels))
        self.mel_len = np.load(os.path.join(c.root, "mel_len.npy")).astype(np.int64)
        self.spec_aug = spec_aug and self.train
        self.with_teacher = with_teacher and self.train
        self.max_tok = c.meta["max_tok"]

    def __getitem__(self, i):
        """学習時 (with_teacher) は末尾に mn10 の教師トークン (max_tok, 960) とその数を足す (ポジのクリップの分)。"""
        self._tg = []
        item = super().__getitem__(i)
        if not self.with_teacher:
            return item
        return (*item, *self._tg[0])

    def load_tok(self, j: int, i: int, salt: int) -> tuple[torch.Tensor, int]:
        n = int(self.mel_len[j])
        mel = np.zeros((self.max_frames, self.n_mels), dtype=np.float32)
        rng = np.random.default_rng((torch.initial_seed() * 1_000_003 + i + salt) % 2 ** 63)
        s, m = 0, n
        if self.train and self.crop_min < 1.0 and n > 64:
            # 始まりは 32 フレーム (= mn10 の 1 トークン、320 ms) の倍数にして、教師のトークンと時間を揃える
            m = int(rng.integers(max(32, math.ceil(n * self.crop_min)), n + 1))
            s = 32 * int(rng.integers(0, (n - m) // 32 + 1))
        mel[:m] = self.mel[j, s:s + m]
        if self.with_teacher:
            a = s // 32
            k = max(0, min(math.ceil(m / 32), int(self.c.tok_len[j]) - a))
            tg = np.zeros((self.max_tok, self.c.tok.shape[-1]), dtype=np.float32)
            tg[:k] = self.c.tok[j, a:a + k]
            self._tg.append((torch.from_numpy(tg), k))
        if self.spec_aug:
            fill = float(mel[:m].mean())
            for _ in range(2):      # 時間マスク (最大 10%) × 2、周波数マスク (最大 16 bin) × 2
                w = int(rng.integers(0, max(1, m // 10) + 1))
                t0 = int(rng.integers(0, max(1, m - w) + 1))
                mel[t0:t0 + w] = fill
                f = int(rng.integers(0, 17))
                f0 = int(rng.integers(0, self.n_mels - f + 1))
                mel[:m, f0:f0 + f] = fill
        return torch.from_numpy(mel), m


class Named(torch.utils.data.Dataset):
    """VPDataset の item の末尾にカテゴリ名 (align の教師) を足す。"""

    def __init__(self, ds: VPDataset):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        c = self.ds.c
        return (*self.ds[i], c.cat_names[int(c.t_cat[i])])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--vp-cache", default="/data2/kato/dataset/vp_cache_coco,/data2/kato/dataset/vp_cache_lvis,"
                                         "/data2/kato/dataset/vp_cache_mapillary")
    p.add_argument("--ap-cache", default="/data2/kato/dataset/ap_cache_fsd50k")
    p.add_argument("--img-cache", default="/data2/kato/dataset/img_cache_224")
    p.add_argument("--out", default="./result/ckpts_omni")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--epoch-steps", type=int, default=2000, help="1 エポックの step 数")
    p.add_argument("--batch-size", type=int, default=128, help="モダリティごとのバッチ (ポジ)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--ref-size", type=int, default=112, help="画像プロンプト (bbox の切り出し) の解像度")
    p.add_argument("--presence-weight", type=float, default=0.5)
    p.add_argument("--align-weight", type=float, default=1.0)
    p.add_argument("--distill-weight", type=float, default=1.0, help="0 で蒸留なし")
    p.add_argument("--resume-image", default=None, help="--eval-only: 画像プロンプトの評価に使うチェックポイント")
    p.add_argument("--resume-audio", default=None, help="--eval-only: 音声プロンプトの評価に使うチェックポイント")
    p.add_argument("--neg-ratio", type=float, default=0.5)
    p.add_argument("--crop-min", type=float, default=0.3)
    p.add_argument("--cat-power", type=float, default=0.5)
    p.add_argument("--audio-ch", type=int, default=64)
    p.add_argument("--img-stem", choices=["patch", "conv"], default="patch",
                   help="画像の入口: patch = 16×16 の生パッチの線形 1 層、conv = 3×3 stride 2 の畳み込み 4 段")
    p.add_argument("--lora-rank", type=int, default=0, help="MiniLM の attention (q/k/v/出力) に画像だけの LoRA (0 = なし)")
    p.add_argument("--img-gca", action="store_true", help="画像用の GCA (テキスト用の GCA の複製) を学習する")
    p.add_argument("--aud-gca", action="store_true", help="音声用の GCA (テキスト用の GCA の複製) を学習する")
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--num-workers", type=int, default=8, help="モダリティごと")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--resume", default=None)
    p.add_argument("--audio-only", action="store_true",
                   help="音声プロンプトだけを学習・評価する (画像のバッチと VP の評価を飛ばす)")
    p.add_argument("--image-only", action="store_true",
                   help="画像プロンプトだけを学習する (音声のバッチを飛ばす。音声の評価は残る)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    log_f = open(os.path.join(args.out, "logs", "train.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    D.set_image_cache(args.img_cache)
    pw, B = args.presence_weight, args.batch_size

    # ── データ ──
    roots = [r for r in args.vp_cache.split(",") if r and not args.audio_only]
    names = [os.path.basename(r.rstrip("/")).replace("vp_cache_", "") for r in roots]
    vp_kw = dict(ref_mode="crop", ref_size=args.ref_size)
    if args.audio_only:
        vp_tr, vp_loader = [], [None] * args.epoch_steps
    else:
        vp_tr = torch.utils.data.ConcatDataset(
            [Named(VPDataset(VPCache(r, "train"), with_neg=pw > 0, **vp_kw)) for r in roots])
        vp_loader = DataLoader(vp_tr, batch_size=B, num_workers=args.num_workers, pin_memory=True,
                               drop_last=True, sampler=RandomSampler(vp_tr, num_samples=args.epoch_steps * B))
    vp_vals = []
    for name, r in zip(names, roots):
        vc = VPCache(r, "val")
        vd = VPDataset(vc, fixed_ref=True, seed=0, with_neg=len(vc.neg_of_img) > 0, **vp_kw)
        vp_vals.append((name, DataLoader(vd, batch_size=B, num_workers=args.num_workers, pin_memory=True),
                        VPMetrics(vc)))
    apc = APCache(args.ap_cache)
    ap_tr = MelDataset(apc, "train", "train", epoch_size=args.epoch_steps * B, cat_power=args.cat_power,
                       crop_min=args.crop_min, with_neg=pw > 0, spec_aug=True,
                       with_teacher=args.distill_weight > 0)
    ap_loader = [None] * args.epoch_steps if args.image_only else \
        DataLoader(ap_tr, batch_size=B, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)

    def ap_eval_set(clip_split):
        ds = MelDataset(apc, "val", clip_split, seed=0, with_neg=True)
        return DataLoader(ds, batch_size=B, num_workers=args.num_workers, pin_memory=True), APMetrics(ds)

    ap_val = ap_eval_set("val")

    # ── モデル ──
    from test import load_tiny
    mm = json.load(open(os.path.join(args.ap_cache, "mel_meta.json")))
    model = OmniPromptPilot(load_tiny(args.base_ckpt), ref_size=args.ref_size, n_mels=mm["n_mels"],
                            audio_ch=args.audio_ch, mel_mean=mm["mean"], mel_std=mm["std"],
                            d_audio_teacher=apc.meta["d_tok"], img_stem=args.img_stem,
                            lora_rank=args.lora_rank, img_gca=args.img_gca,
                            aud_gca=args.aud_gca).to(DEVICE)
    params = [q for q in model.parameters() if q.requires_grad]
    log(f"Args: {json.dumps(vars(args))}")
    log(f"VP train targets={len(vp_tr):,}  AP train targets={len(ap_tr.idx):,}  "
        f"trainable={sum(q.numel() for q in params):,}")
    view_img, view_aud = _PromptView(model, "image"), _PromptView(model, "audio")
    topk = model.base.presence_topk

    def evaluate_all() -> dict:
        with torch.no_grad():
            vp = {name: evaluate_vp(view_img, vl, vm, pw) for name, vl, vm in vp_vals}
            ap = evaluate_ap(view_aud, *ap_val, pw)
        vp_loss = float(np.mean([r["loss"] for r in vp.values()])) if vp else 0.0
        return {"loss": vp_loss + ap["loss"], "vp_loss": vp_loss, "vp": vp, "ap": ap}

    def fmt(r) -> str:
        def one(v):
            s = f"PA={v['pa']:.2f} AHP={v['ahp']:.2f}"
            if "presence" in v:
                s += f" auroc={v['presence']['auroc']:.4f}"
            return s
        return (f"val={r['loss']:.4f}  " + "  ".join(f"{k}: {one(v)}" for k, v in r["vp"].items())
                + f"  | audio: {one(r['ap'])} macro PA={r['ap']['pa_macro']:.2f}")

    def load(path, skip: str = ""):
        c = torch.load(path, map_location=DEVICE, weights_only=True)
        # 画像の入口 (img_*) だけは構成が違うことがある (例: patch の入口で学習した音声チェックポイント)。
        # 音声の経路は画像の入口を使わないので、そのときは img_* を読まずに今の値のまま残す。
        cur = model.state_dict()
        ck_st = c["omni_state"]
        stem_diff = any(k.startswith("img_") and (k not in cur or cur[k].shape != v.shape) for k, v in ck_st.items())
        if stem_diff:
            ck_st = {k: v for k, v in ck_st.items() if not k.startswith("img_")}
            log("  画像の入口の構成が違うので img_* は読まずに残す")
        missing = model.load_state_dict(ck_st, strict=False)
        bad = [k for k in missing.missing_keys
               if (not k.startswith("base.") or ".experts." in k) and "_distill." not in k
               and not (skip and k.startswith(skip))
               and not (stem_diff and k.startswith("img_"))]
        assert not bad, f"チェックポイントに無い学習パラメータ: {bad[:5]}"
        log(f"load: {path} (epoch {c.get('epoch')})")
        return c

    start_epoch, best, ck = 1, math.inf, None
    best_img = best_aud = math.inf
    if args.resume:
        ck = load(args.resume)
        start_epoch, best = ck.get("epoch", 0) + 1, ck.get("best_val", math.inf)
        best_img, best_aud = ck.get("best_img", math.inf), ck.get("best_aud", math.inf)

    if args.eval_only:
        # 画像と音声で別のチェックポイントを使える (それぞれの val loss で選んだもの)
        if args.resume_image:
            load(args.resume_image, skip="aud_gca.")   # 画像のチェックポイントに音声の GCA が無くてもよい
        with torch.no_grad():
            vp = {name: evaluate_vp(view_img, vl, vm, pw) for name, vl, vm in vp_vals}
        if args.resume_audio:
            load(args.resume_audio, skip="img_gca.")
        ev = ap_eval_set("eval")
        with torch.no_grad():
            ap = evaluate_ap(view_aud, *ap_val, pw)
            vp_loss = float(np.mean([v["loss"] for v in vp.values()])) if vp else 0.0
            r = {"loss": vp_loss + ap["loss"], "vp_loss": vp_loss, "vp": vp, "ap": ap}
            log(f"[eval] {fmt(r)}")
            r["ap_eval_clips"] = evaluate_ap(view_aud, *ev, pw)
        q = r["ap_eval_clips"]
        log(f"[audio, eval clips] PA={q['pa']:.2f} AHP={q['ahp']:.2f} macro PA={q['pa_macro']:.2f} "
            f"AHP={q['ahp_macro']:.2f} auroc={q['presence']['auroc']:.4f}")
        json.dump(r, open(os.path.join(args.out, "logs", "eval_omni.json"), "w"), indent=1)
        return

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total = args.epoch_steps * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup_steps)
        * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))))
    for _ in range((start_epoch - 1) * args.epoch_steps):
        sched.step()
    if ck is not None and "opt_state" in ck:
        opt.load_state_dict(ck["opt_state"])
    hist_path = os.path.join(args.out, "history.json")
    history = [h for h in json.load(open(hist_path)) if h["epoch"] < start_epoch] \
        if args.resume and os.path.exists(hist_path) else []

    def step_loss(fn, img, prompt, prompt_n, has_n, dist, texts, distill):
        """1 モダリティの損失 → (合計, heat, pres, align, dist)。prompt は引数のタプル (ポジ)、prompt_n はネガ。
        distill(h, mask) → ポジの分の蒸留損失。"""
        k = int(len(img) * args.neg_ratio) if pw > 0 else 0
        x = [torch.cat([a, b[:k]]) for a, b in zip(prompt, prompt_n)] if k else list(prompt)
        P = len(img)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, e, hs, mask = fn(torch.cat([img, img[:k]]) if k else img, *x, return_emb=True)
            dl = distill(hs[:P], mask[:P]) if args.distill_weight > 0 else torch.zeros((), device=DEVICE)
        z, e = z.float(), e.float()
        heat = -(dist * F.log_softmax(z[:P], -1)).sum(-1).mean()
        pres = torch.zeros((), device=DEVICE)
        if k:
            s = presence_score(z, topk)
            pres = presence_loss(s[:P], s[P:], has_n[:k])
        align = (1 - (e[:P] * model.text_embedding(texts)).sum(-1)).mean()
        loss = heat + pw * pres + args.align_weight * align + args.distill_weight * dl
        return loss, heat, pres, align, dl

    keys = [f"{m}_{k}" for m in ("img", "aud") for k in ("heat", "pres", "align", "dist")]
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        run = {k: 0.0 for k in keys}
        for step, (bv, ba) in enumerate(zip(vp_loader, ap_loader), 1):
            opt.zero_grad(set_to_none=True)
            if bv is not None:
                # 画像プロンプト: (img, ref, box, dist, idx, [ref_n, box_n, has_n, cn,] name)
                img, ref, box, dist = (t.to(DEVICE, non_blocking=True) for t in bv[:4])
                neg = [t.to(DEVICE, non_blocking=True) for t in bv[5:8]] if pw > 0 else [ref, box, None]
                out = step_loss(model.forward_image, img, (ref, box), neg[:2], neg[2], dist, list(bv[-1]),
                                lambda h, m: model.distill_image_loss(h, ref))
                out[0].backward()
                for key, v in zip(keys[:4], out[1:]):
                    run[key] += v.item()
            if ba is not None:
                # 音声プロンプト: (img, mel, mel_len, dist, t, [mel_n, len_n, has_n, kn,] tok_t, tok_t_len)
                img, mel, mlen, dist = (t.to(DEVICE, non_blocking=True) for t in ba[:4])
                neg = [t.to(DEVICE, non_blocking=True) for t in ba[5:8]] if pw > 0 else [mel, mlen, None]
                texts = [apc.names[int(ap_tr.cat[t])] for t in ba[4].tolist()]
                if args.distill_weight > 0:
                    tok_t, tok_n = ba[-2].to(DEVICE, non_blocking=True), ba[-1].to(DEVICE, non_blocking=True)
                out = step_loss(model.forward_audio, img, (mel, mlen), neg[:2], neg[2], dist, texts,
                                lambda h, m: model.distill_audio_loss(h, m, tok_t, tok_n))
                out[0].backward()
                for key, v in zip(keys[4:], out[1:]):
                    run[key] += v.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if step % 100 == 0:
                print(f"  [train] {step}/{args.epoch_steps}  "
                      + "  ".join(f"{k}={v / step:.4f}" for k, v in run.items())
                      + f"  {time.time() - t0:.0f}s", flush=True)
        n = args.epoch_steps
        r = evaluate_all()
        log(f"[{epoch:3d}/{args.epochs}] " + " ".join(f"{k}={v / n:.4f}" for k, v in run.items())
            + f"  {fmt(r)}  lr={sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s")
        history.append({"epoch": epoch, **{k: v / n for k, v in run.items()}, **r})
        json.dump(history, open(hist_path, "w"), indent=2)
        ck = {"omni_state": model.trainable_state_dict(), "args": vars(args), "epoch": epoch, "val": r,
              "best_val": min(best, r["loss"]), "best_img": min(best_img, r["vp_loss"]),
              "best_aud": min(best_aud, r["ap"]["loss"]), "opt_state": opt.state_dict()}
        torch.save(ck, os.path.join(args.out, "last.pth"))
        if r["loss"] < best:
            best = r["loss"]
            torch.save(ck, os.path.join(args.out, "best_model.pth"))
            log(f"  -> best checkpoint (val_loss={best:.4f})")
        if r["vp_loss"] < best_img and not args.audio_only:
            best_img = r["vp_loss"]
            torch.save(ck, os.path.join(args.out, "best_image.pth"))
            log(f"  -> best image checkpoint (vp val_loss={best_img:.4f})")
        if r["ap"]["loss"] < best_aud and not args.image_only:
            best_aud = r["ap"]["loss"]
            torch.save(ck, os.path.join(args.out, "best_audio.pth"))
            log(f"  -> best audio checkpoint (ap val_loss={best_aud:.4f})")


if __name__ == "__main__":
    main()
