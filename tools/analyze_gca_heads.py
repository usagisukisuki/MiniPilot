"""
analyze_gca_heads.py - GCA (cross-attention) をヘッドごとに解析する

tools/analyze_gca.py の層ごとの解析を attention head 単位に分解する。各モデル・各 GCA 層・各ヘッドについて
RefCOCO 等の評価データで以下を集計する。

  何を見ているか
    content   : 内容語 (先頭/末尾の特殊トークン以外) への attention の割合
    first/last: 先頭 / 末尾の特殊トークンへの attention の割合
    spatial   : 位置語 (left, right, top, ...) への注目の偏り。内容語 attention のうち位置語に向かう割合 ÷
                内容語のうち位置語の割合 (1 = 偏りなし)。位置語を含むサンプルだけで平均
    entropy   : パッチごとのトークン方向の attention エントロピー / log(トークン数) (0 = 1 語に集中、1 = 一様)
    ca_lift   : 内容語への attention 量のパッチ分布の bbox lift (1 = 一様)
  どれだけ効いているか
    rel       : そのヘッドが残差ストリームに加える更新 tanh(gate)·W_o[:, h]·o_h の相対ノルム mean_patch ‖c_h‖/‖x‖
    share     : 層内のヘッド間での ‖c_h‖ の割合
    c_lift    : ‖c_h‖ のパッチ分布の bbox lift
  取り除いたらどうなるか (--n-ablate サンプル)
    dPA/dAHP  : そのヘッドの出力射影の列を 0 にしたときの最終出力の PA / AHP の変化 (pt)

ヘッドごとの更新 c_h の和 (+ 出力 bias) が GCA の更新 Δx と一致することを最初のサンプルで確認する。

使い方:
  CUDA_VISIBLE_DEVICES=0 python tools/analyze_gca_heads.py \\
      --steervit-ckpt "./pretrained_weights/steervit_dinov2_base (1).pth" \\
      --tiny gcafix=./result/ckpts_minipilot_steervit_distill_gcafix/best_model.pth \\
      --tiny deep6=./result/ckpts_minipilot_steervit_distill_gcafix_deep6/best_model.pth \\
      --dataset refcoco --split val --n 500 --n-ablate 300 --out ./analysis/gca_heads
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze_gca import SteerViTWrap, TinyWrap, bbox_mask, lift, pa_ahp, DEV  # noqa: E402
from dataset import RefCOCOLocalDataset, COCO_ROOT  # noqa: E402

SPATIAL = {"left", "right", "top", "bottom", "middle", "center", "centre", "front", "back", "behind",
           "upper", "lower", "near", "far", "closest", "closer", "nearest", "farthest", "furthest",
           "above", "below", "under", "next", "side", "corner", "edge", "first", "second", "third",
           "last", "leftmost", "rightmost", "topmost", "bottommost", "background", "foreground"}


def _norm_tok(t: str) -> str:
    return t.replace("Ġ", "").replace("##", "").lower()


# ─── ヘッドごとの attention と更新を GCA の入力から計算し直す ─────────────────────
class HeadProbe:
    """各 GCA の forward hook で、ヘッドごとの attention (H, N, L) と更新 c_h (H, N, d) を計算する。"""

    def __init__(self, w):
        self.w = w
        self.attn, self.contrib, self.bias, self.xin, self.dx = {}, {}, {}, {}, {}
        self.o = {}            # ヘッドごとの attention 出力 o_h (H, N, hd)、mean ablation の平均を取る用
        self.add_const = {}    # mean ablation: {block: (N, d)} を GCA の出力に足す
        self.is_sv = isinstance(w, SteerViTWrap)
        if self.is_sv:
            self.mods = {li: w.tr.blocks[li].gated_cross_attn for li in w.gca_layers}
        else:
            self.mods = dict(w.m.vision_model.gca_items())
        for li, mod in self.mods.items():
            mod.register_forward_hook(self._hook(li), with_kwargs=True)
        self.n_heads = {li: self._heads(mod)[0] for li, mod in self.mods.items()}

    def _heads(self, mod):
        if self.is_sv:
            return mod.cross_attn.num_heads, mod.cross_attn.head_dim
        return mod.attn.num_heads, mod.attn.head_dim

    def out_weight(self, li):
        mod = self.mods[li]
        return mod.cross_attn.to_out.weight if self.is_sv else mod.attn.out_proj.weight

    @torch.no_grad()
    def _hook(self, li):
        def hook(mod, args, kwargs, out):
            x = args[0]
            kv = args[1] if len(args) > 1 else kwargs.get("text_feats", kwargs.get("kv"))
            H, hd = self._heads(mod)
            B, N, _ = x.shape
            if self.is_sv:
                ca = mod.cross_attn
                q = ca.to_q(ca.norm(x))
                k, v = ca.to_kv(kv).chunk(2, dim=-1)
                wo, bo = ca.to_out.weight, None
                gate = mod.attn_gate.tanh()
            else:
                q_in = mod.norm_q(x)
                kvp = mod.proj_kv(mod.norm_kv(kv))
                W, b = mod.attn.in_proj_weight, mod.attn.in_proj_bias
                Wq, Wk, Wv = W.chunk(3)
                bq, bk, bv = b.chunk(3)
                q, k, v = F.linear(q_in, Wq, bq), F.linear(kvp, Wk, bk), F.linear(kvp, Wv, bv)
                wo, bo = mod.attn.out_proj.weight, mod.attn.out_proj.bias
                gate = mod.gate.tanh()
            L = k.shape[1]
            q = q.view(B, N, H, hd).transpose(1, 2).float()
            k = k.view(B, L, H, hd).transpose(1, 2).float()
            v = v.view(B, L, H, hd).transpose(1, 2).float()
            a = (q @ k.transpose(-1, -2) / math.sqrt(hd)).softmax(-1)          # (B, H, N, L)
            o = a @ v                                                           # (B, H, N, hd)
            wo_h = wo.float().view(wo.shape[0], H, hd)                          # (d, H, hd)
            c = torch.einsum("bhnk,dhk->bhnd", o, wo_h) * gate.float()          # (B, H, N, d)
            self.attn[li] = a[0]
            self.contrib[li] = c[0]
            self.bias[li] = (gate.float() * bo.float()) if bo is not None else None
            self.xin[li] = x[0].float()
            self.o[li] = o[0]
            self.gate_wo = getattr(self, "gate_wo", {})
            self.gate_wo[li] = (wo_h, gate.float())
            o_ = out[0] if isinstance(out, tuple) else out
            self.dx[li] = (o_[0].float() - x[0].float())
            if li in self.add_const:
                new = o_ + self.add_const[li].to(o_.dtype)
                return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        return hook

    def mean_contrib(self, li, h, o_mean):
        """ヘッド h の出力を平均 o_mean (N, hd) に置き換えたときの更新 tanh(gate)·W_o[:, h]·o_mean (N, d)。"""
        wo_h, gate = self.gate_wo[li]
        return (o_mean[h] @ wo_h[:, h, :].T) * gate

    def clear(self):
        for d in (self.attn, self.contrib, self.bias, self.xin, self.dx):
            d.clear()


@torch.no_grad()
def final_heat(w):
    h = w.probe.layer_out[w.n_layers - 1][0]
    logits = w.m.lin_seg_head(w.tr.norm(h)[w.np:]).squeeze(-1).float()
    return F.softmax(logits, -1).cpu()


@torch.no_grad()
def head_metrics(w, hp, toks, bbox):
    """1 サンプルの (層, ヘッド) ごとの指標。"""
    g, npf = w.g, w.np
    mask = bbox_mask(bbox, g)
    nt = len(toks)
    content = torch.ones(nt, dtype=torch.bool)
    content[0] = False; content[-1] = False
    if content.sum() == 0:
        content[:] = True
    spatial = torch.tensor([_norm_tok(t) in SPATIAL for t in toks]) & content
    out = {}
    for li in hp.mods:
        a = hp.attn[li][:, npf:, :nt]                         # (H, N, L)
        c = hp.contrib[li][:, npf:]                           # (H, N, d)
        xn = hp.xin[li][npf:].norm(dim=-1).clamp(min=1e-6)    # (N,)
        cn = c.norm(dim=-1)                                   # (H, N)
        cdev = content.to(a.device)
        cmass = a[:, :, cdev].sum(-1)                         # (H, N)
        ent = -(a.clamp(min=1e-12).log() * a).sum(-1) / math.log(max(nt, 2))
        rows = []
        tot = cn.sum(0).clamp(min=1e-12)
        for h in range(a.shape[0]):
            r = {
                "content": float(cmass[h].mean()),
                "first": float(a[h, :, 0].mean()),
                "last": float(a[h, :, nt - 1].mean()),
                "entropy": float(ent[h].mean()),
                "ca_lift": lift(cmass[h].cpu(), mask),
                "rel": float((cn[h] / xn).mean()),
                "share": float((cn[h] / tot).mean()),
                "c_lift": lift(cn[h].cpu(), mask),
            }
            if spatial.any():
                sp = a[h][:, spatial.to(a.device)].sum(-1)
                frac = float(spatial.sum()) / float(content.sum())
                r["spatial"] = float((sp / cmass[h].clamp(min=1e-12)).mean()) / frac
            rows.append(r)
        out[li] = rows
    return out


@torch.no_grad()
def check_decomposition(w, hp):
    errs = []
    for li in hp.mods:
        rec = hp.contrib[li].sum(0)
        if hp.bias[li] is not None:
            rec = rec + hp.bias[li]
        dx = hp.dx[li]
        errs.append(float((rec - dx).norm() / dx.norm().clamp(min=1e-12)))
    return max(errs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steervit-ckpt", default=None)
    p.add_argument("--tiny", action="append", default=[], help="name=ckpt (複数可)")
    p.add_argument("--dataset", default="refcoco", choices=["refcoco", "refcoco+", "refcocog"])
    p.add_argument("--split", default="val")
    p.add_argument("--coco-root", default=COCO_ROOT)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--n-ablate", type=int, default=300, help="ablation に使うサンプル数 (先頭から)")
    p.add_argument("--out", default="./analysis/gca_heads")
    p.add_argument("--ablate-mode", default="zero", choices=["zero", "mean", "both"],
                   help="zero = ヘッドの出力を 0 に / mean = 全サンプルの位置ごとの平均出力に置き換える / both = 両方")
    p.add_argument("--no-steervit", action="store_true", help="SteerViT を解析しない (--steervit-ckpt は不要)")
    args = p.parse_args()
    if not args.no_steervit and not args.steervit_ckpt:
        p.error("--steervit-ckpt is required unless --no-steervit")
    modes = ["zero", "mean"] if args.ablate_mode == "both" else [args.ablate_mode]
    os.makedirs(args.out, exist_ok=True)

    ds = RefCOCOLocalDataset(refcoco_dir=os.path.join(args.coco_root, args.dataset), coco_root=args.coco_root,
                             split=args.split, full_img_size=224, max_samples=args.n, seed=0, fix_text=True)
    models = ([] if args.no_steervit else [SteerViTWrap(args.steervit_ckpt)]) + \
        [TinyWrap(*t.split("=", 1)) for t in args.tiny]
    probes = {w.name: HeadProbe(w) for w in models}

    # ── 1. ヘッドごとの指標 (全サンプル) ────────────────────────────────────
    agg = {w.name: {} for w in models}
    base = {w.name: [] for w in models}       # ablation の基準 (PA, AHP)
    o_sum = {w.name: {} for w in models}      # mean ablation 用: ヘッド出力 o_h の位置ごとの和 (H, N, hd)
    for i in range(len(ds)):
        img, bbox, text = ds[i]
        for w in models:
            hp = probes[w.name]
            hp.clear()
            toks, _ = w.run(img, text)
            if i == 0:
                print(f"[{w.name}] ヘッド分解の再構成誤差 (最大 相対) = {check_decomposition(w, hp):.2e}", flush=True)
            for li, o in hp.o.items():
                o_sum[w.name][li] = o_sum[w.name].get(li, 0) + o
            for li, rows in head_metrics(w, hp, toks, bbox).items():
                for h, r in enumerate(rows):
                    d = agg[w.name].setdefault(li, {}).setdefault(h, {})
                    for k, v in r.items():
                        d.setdefault(k, []).append(v)
            if i < args.n_ablate:
                heat = final_heat(w)
                base[w.name].append(pa_ahp(heat, bbox, bbox_mask(bbox, w.g), w.g))
        if i % 100 == 0:
            print(f"  metrics {i}/{len(ds)}", flush=True)

    # ── 2. ablation: ヘッドの出力射影の列を 0 にして最終出力を測る ─────────────
    #   zero: ヘッドの更新を 0 にする (平均的な出力 = オフセットも消える)
    #   mean: ヘッドの出力 o_h を全サンプルの位置ごとの平均に置き換える (オフセットは残し、入力ごとの情報だけ消す)
    n_ab = min(args.n_ablate, len(ds))
    samples = [ds[i] for i in range(n_ab)]
    ablate = {w.name: {} for w in models}
    for w in models:
        hp = probes[w.name]
        b_pa = float(np.mean([x[0] for x in base[w.name]])) * 100
        b_ahp = float(np.mean([x[1] for x in base[w.name]])) * 100
        for li in sorted(hp.mods):
            W = hp.out_weight(li)
            H = hp.n_heads[li]
            hd = W.shape[1] // H
            o_mean = o_sum[w.name][li] / len(ds)                     # (H, N, hd)
            for h in range(H):
                res = {}
                for mode in modes:
                    saved = W.data[:, h * hd:(h + 1) * hd].clone()
                    if mode == "mean":
                        hp.add_const[li] = hp.mean_contrib(li, h, o_mean)
                    W.data[:, h * hd:(h + 1) * hd] = 0
                    pas, ahps = [], []
                    try:
                        for img, bbox, text in samples:
                            hp.clear()
                            w.run(img, text)
                            pa, ahp = pa_ahp(final_heat(w), bbox, bbox_mask(bbox, w.g), w.g)
                            pas.append(pa); ahps.append(ahp)
                    finally:
                        W.data[:, h * hd:(h + 1) * hd] = saved
                        hp.add_const.pop(li, None)
                    sfx = "" if mode == "zero" else "_mean"
                    res["dPA" + sfx] = float(np.mean(pas)) * 100 - b_pa
                    res["dAHP" + sfx] = float(np.mean(ahps)) * 100 - b_ahp
                ablate[w.name].setdefault(li, {})[h] = res
            print(f"  ablation [{w.name}] block {li} done", flush=True)
        ablate[w.name]["base"] = {"PA": b_pa, "AHP": b_ahp}

    # ── 3. 集計と出力 ─────────────────────────────────────────────────────
    summary = {}
    for w in models:
        layers = {}
        for li in sorted(agg[w.name]):
            heads = {}
            for h in sorted(agg[w.name][li]):
                d = {k: float(np.mean(v)) for k, v in agg[w.name][li][h].items()}
                d["spatial_n"] = len(agg[w.name][li][h].get("spatial", []))
                d.update(ablate[w.name][li][h])
                heads[str(h)] = d
            layers[str(li)] = {"gate": w.gates[li], "heads": heads}
        summary[w.name] = {"ckpt": getattr(w, "ckpt", args.steervit_ckpt), "layers": layers,
                           "base_ablate": ablate[w.name]["base"]}
    meta = {"dataset": args.dataset, "split": args.split, "n": len(ds), "n_ablate": n_ab, "ablate_mode": args.ablate_mode}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"meta": meta, "models": summary}, f, indent=1)
    plot_heads(summary, os.path.join(args.out, "heads.png"))

    for name, s in summary.items():
        b = s["base_ablate"]
        print(f"\n== {name}  (ablation 基準: PA {b['PA']:.1f}  AHP {b['AHP']:.1f}, n={n_ab})")
        abl = [k for k in ("dPA", "dAHP", "dPA_mean", "dAHP_mean")
               if k in next(iter(next(iter(s["layers"].values()))["heads"].values()))]
        print("block head  gate  content first  last  spatial entropy ca_lift   rel  share c_lift "
              + " ".join(f"{k:>9}" for k in abl))
        for li, L in s["layers"].items():
            for h, d in L["heads"].items():
                sp = f"{d['spatial']:6.2f}" if "spatial" in d else "   -  "
                print(f"{int(li):5d} {int(h):4d} {L['gate']:6.3f} {d['content']:6.3f} {d['first']:5.3f} {d['last']:5.3f} "
                      f"{sp}  {d['entropy']:6.3f} {d['ca_lift']:6.3f} {d['rel']:6.3f} {d['share']:5.3f} "
                      f"{d['c_lift']:6.3f} " + " ".join(f"{d[k]:9.2f}" for k in abl))


def plot_heads(summary, path):
    """モデルごとに (層 × ヘッド) のヒートマップを指標ごとに並べる。"""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [("content", "content", "viridis"), ("spatial", "spatial (1 = no bias)", "viridis"),
            ("entropy", "entropy", "viridis"), ("rel", "‖c_h‖/‖x‖", "viridis"),
            ("c_lift", "update lift in bbox", "coolwarm"), ("dPA", "ablation ΔPA (pt)", "coolwarm"),
            ("dAHP", "ablation ΔAHP (pt)", "coolwarm"),
            ("dPA_mean", "mean-ablation ΔPA (pt)", "coolwarm"), ("dAHP_mean", "mean-ablation ΔAHP (pt)", "coolwarm")]
    present = {k for s in summary.values() for L in s["layers"].values() for d in L["heads"].values() for k in d}
    keys = [t for t in keys if t[0] in present]
    names = list(summary)
    fig, axs = plt.subplots(len(names), len(keys), figsize=(3.0 * len(keys), 2.6 * len(names)), squeeze=False)
    for r, name in enumerate(names):
        layers = summary[name]["layers"]
        lis = list(layers)
        H = max(len(layers[li]["heads"]) for li in lis)
        for c, (k, title, cmap) in enumerate(keys):
            m = np.full((len(lis), H), np.nan)
            for i, li in enumerate(lis):
                for h, d in layers[li]["heads"].items():
                    if k in d:
                        m[i, int(h)] = d[k]
            ax = axs[r, c]
            if cmap == "coolwarm":
                center = 1.0 if k == "c_lift" else 0.0
                span = np.nanmax(np.abs(m - center)) if np.isfinite(m).any() else 1.0
                im = ax.imshow(m, cmap=cmap, vmin=center - span, vmax=center + span, aspect="auto")
            else:
                im = ax.imshow(m, cmap=cmap, aspect="auto")
            fig.colorbar(im, ax=ax, fraction=0.046)
            ax.set_yticks(range(len(lis))); ax.set_yticklabels([f"b{li}" for li in lis], fontsize=7)
            ax.set_xticks(range(H)); ax.set_xticklabels(range(H), fontsize=6 if H > 8 else 8)
            if r == 0:
                ax.set_title(title, fontsize=9)
            if c == 0:
                ax.set_ylabel(name, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
