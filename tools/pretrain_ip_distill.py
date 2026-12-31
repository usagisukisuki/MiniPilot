"""
pretrain_ip_distill.py - 蒸留だけの事前学習 (OmniMatchPilot の画像の入口・画像用の FFN・img_distill)

train_image_prompt.py と同じ学習用の画像 (LVIS / Mapillary / VG) の無作為な場所を見本の枠にし、同じ切り出し (枠の 2 倍、224px) を
MiniLM と DINOv3 (お手本。学習中だけ) に入れて、MiniLM の出力をお手本に近づける。ラベルは使わない。
損失 = マスごとの 1 − cos + 画像の平均を引いた特徴どうしの 1 − cos (OmniMatchPilot.aux の蒸留と同じ)。
評価 = 学習に使わない画像の「物の周り」と「無作為な場所」での同じ損失。

使い方:
  bash tools/run_gpu0.sh tools/pretrain_ip_distill.py --img-root /home/kato/minipilot_img_cache --out ./result/ckpts_ip_distill
  今の版を測る: bash tools/run_gpu0.sh tools/pretrain_ip_distill.py --eval-only a/best_model.pth b/best_model.pth
続きの学習: tools/train_image_prompt.py --resume ./result/ckpts_ip_distill/best_model.pth (まとめて: tools/run_image_prompt.sh)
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_image_prompt import DEV, R, VG, OmniMatchPilot, Pairs, Store, VPCache, free_cpu, limit, load_tiny, to_gpu  # noqa: E402


def rand_box(rng):
    """無作為な枠 (相対 xyxy)。一辺は 0.04 〜 0.8 (対数で一様)、縦横比は 1/2 〜 2。小さい枠 = 傷や表面の模様くらいの大きさ。"""
    s, a = math.exp(rng.uniform(math.log(0.04), math.log(0.8))), math.exp(rng.uniform(-0.35, 0.35))
    w, h = min(s * a, 0.95), min(s / a, 0.95)
    x, y = rng.random() * (1 - w), rng.random() * (1 - h)
    return [x, y, x + w, y + h]


class Crops(Dataset):
    """1 件 = 1 枚の画像から k 個の (切り出し 224px, 切り出し内の枠)。fixed = [(path, 枠)] なら 1 個ずつ。"""

    def __init__(self, store, paths, n, k=4, fixed=None):
        self.s, self.paths, self.n, self.k, self.fixed = store, paths, n, k, fixed

    def __len__(self):
        return self.n if self.fixed is None else len(self.fixed)

    def __getitem__(self, i):
        if self.fixed is not None:
            p, b = self.fixed[i]
            x, q = Pairs.crop(None, self.s.load(p, 512), b, 224, 0.5, False)
            return x[None], q.float()[None]
        rng = random.Random(torch.initial_seed() * 1_000_003 + i)
        im = self.s.load(self.paths[rng.randrange(len(self.paths))], 512)
        r = [Pairs.crop(None, im, rand_box(rng), 224, 0.5, rng.random() < 0.5) for _ in range(self.k)]
        return torch.stack([x for x, _ in r]), torch.stack([q for _, q in r]).float()


def losses(model, x, box):
    """→ (マスごとの 1 − cos, 平均を引いた 1 − cos)、どちらも (B,)。"""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h, t = model.lm(x, box), model.teacher(x)
    s = F.normalize(model.img_distill(h[:, 2:-2].float()).float(), dim=-1)
    c = lambda q: q - q.mean(1, keepdim=True)  # noqa: E731
    return (1 - F.cosine_similarity(s, t, dim=-1)).mean(1), (1 - F.cosine_similarity(c(s), c(t), dim=-1)).mean(1)


@torch.no_grad()
def evaluate(model, val, workers):
    model.eval()
    res = {}
    for name, ds in val.items():
        v = [torch.stack(losses(model, *(t.flatten(0, 1) for t in to_gpu(b)))) for b in DataLoader(ds, 256, num_workers=workers, worker_init_fn=free_cpu)]
        a, c = torch.cat(v, 1).mean(1).tolist()
        res[name] = {"cos": a, "centered": c, "sum": a + c}
    res["loss"] = float(np.mean([r["sum"] for r in res.values()]))
    return res


def sets(store, val_n):
    """→ (学習 / 評価の画像, 評価だけの画像, 評価の問題)。"""
    cats = {s: [limit(VPCache(f"{R}/vp_cache_{n}", s), store) for n in ("lvis", "mapillary")] for s in ("train", "val")}
    vg = {s: VG(store, s == "val") for s in ("train", "val")}
    paths = {s: sorted(set(vg[s].path) | {os.path.abspath(q) for c in cats[s] for q in c.img_path.values() if os.path.abspath(q) in store.size}) for s in vg}
    held = sorted(set(paths["val"]) - set(paths["train"]))
    rng, v = random.Random(0), vg["val"]
    vi = [i for i in rng.sample(range(len(v.im)), min(4 * val_n, len(v.im))) if v.path[v.im[i]] in set(held)][:val_n]
    val = {"物の周り": Crops(store, None, 0, fixed=[(v.path[v.im[i]], [float(q) for q in v.box[i]]) for i in vi]),
           "好きな場所": Crops(store, None, 0, fixed=[(q, rand_box(rng)) for q in rng.sample(held, min(val_n, len(held)))])}
    return paths, held, val


def fmt(r):
    return f"loss {r['loss']:.4f}  " + "  ".join(f"{k} {v['sum']:.3f} (そのまま {v['cos']:.3f} / 平均を引く {v['centered']:.3f})" for k, v in r.items() if k != "loss")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--out", default="./result/ckpts_ip_distill")
    p.add_argument("--img-root", default=R)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=192, help="画像の枚数。切り出しはこの --crops 倍")
    p.add_argument("--crops", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--val-n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-only", nargs="+", default=None)
    a = p.parse_args()
    torch.manual_seed(a.seed), random.seed(a.seed), np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    lf = open(os.path.join(a.out, "train.log"), "a")

    def log(m):
        m = f"[{time.strftime('%m-%d %H:%M:%S')}] {m}"
        print(m, flush=True), lf.write(m + "\n"), lf.flush()

    store = Store(a.img_root)
    paths, held, val = sets(store, a.val_n)
    log(f"args {json.dumps(vars(a))}")
    log(f"学習の画像 {len(paths['train']):,}  評価だけの画像 {len(held):,}  評価の件数 { {k: len(d) for k, d in val.items()} }")
    model = OmniMatchPilot(load_tiny(a.base_ckpt)).to(DEV)
    if a.eval_only:
        for c in a.eval_only:
            q = torch.load(c, map_location=DEV, weights_only=True)
            miss = model.load_state_dict(q["state"], strict=False).unexpected_keys
            log(f"{c} step {q['step']} {'余分 ' + str(miss) if miss else ''}\n    {fmt(evaluate(model, val, a.workers))}")
        return
    use = [q for n, q in model.named_parameters() if q.requires_grad and not n.startswith("m_last")]
    log(f"学習するパラメータ {sum(q.numel() for q in use):,}")
    opt = torch.optim.AdamW(use, lr=a.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * s / a.steps))))
    dl = DataLoader(Crops(store, paths["train"], a.steps * a.batch_size, a.crops), a.batch_size, num_workers=a.workers, pin_memory=True,
                    drop_last=True, prefetch_factor=2, worker_init_fn=free_cpu)
    best, hist, run, t0 = math.inf, [], [], time.time()
    model.train()
    for step, b in enumerate(dl, 1):
        l1, l2 = losses(model, *(t.flatten(0, 1) for t in to_gpu(b)))
        opt.zero_grad(set_to_none=True)
        (l1.mean() + l2.mean()).backward()
        torch.nn.utils.clip_grad_norm_(use, 1.0)
        opt.step(), sch.step()
        run.append(torch.stack([l1.mean().detach(), l2.mean().detach()]))
        if step % 200 == 0:
            q = torch.stack(run).mean(0).tolist()
            log(f"{step}/{a.steps} 蒸留 {sum(q):.3f} (そのまま {q[0]:.3f} / 平均を引く {q[1]:.3f})  {time.time() - t0:.0f}s")
            run = []
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate(model, val, a.workers)
            model.train()
            log(f"[val {step}] {fmt(r)}")
            hist.append({"step": step, **r})
            json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), ensure_ascii=False, indent=1)
            if r["loss"] < best:
                best = r["loss"]
                torch.save({"state": model.trainable_state_dict(), "args": vars(a), "step": step, "val": r}, os.path.join(a.out, "best_model.pth"))


if __name__ == "__main__":
    main()
