"""
analyze_gca.py - SteerViT と MiniPilot の Gated Cross Attention (GCA) を層ごとに比較する

各モデル・各層について以下を RefCOCO 等の評価データで集計し、可視化する。
  gate        : tanh(gate) (テキスト注入の強さ、静的)
  rel_update  : GCA が残差ストリームに加える更新の相対ノルム  mean_patch ||Δx|| / ||x||
  update_lift : ||Δx|| をパッチ上の分布とみたときの bbox 内質量 / bbox 面積比 (1 = 一様)
  ca_content  : CA attention のうち内容語 (先頭/末尾の特殊トークン以外) に向かう割合
  ca_lift     : 「内容語への CA attention」のパッチ分布の bbox lift
  lens_pa/ahp : その層の残差ストリームに final norm + lin_seg_head をかけたヒートマップの PA / AHP
                (logit lens。最終層は実際の出力と一致する)

層の番号はビジョンバックボーンのブロック番号 (0..11)。
  SteerViT : GCA はブロック 1,3,...,11 の self-attention の前 (6 層)
  MiniPilot: GCA は各ブロックの後 (12 層、旧) / self-attention の前 (12 層、--gca-pos pre)
logit lens は「その層の GCA とブロックを両方通った後」の特徴で揃えている。

使い方:
  CUDA_VISIBLE_DEVICES=0 python tools/analyze_gca.py \\
      --steervit-ckpt ./pretrained_weights/steervit_dinov2_base.pth \\
      --tiny distill=./result/ckpts_minipilot_steervit_distill/best_model.pth \\
      --tiny bbox=./result/ckpts_minipilot_steervit/best_model.pth \\
      --dataset refcoco --split val --n 500 --out ./analysis/gca
"""

from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import RefCOCOLocalDataset, COCO_ROOT  # noqa: E402
from model import STEERVIT_IMG_SIZE, TinySteerViT  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# ─── 共通: bbox マスク (test.py の AHP と同じ「少しでも重なるパッチ」) ──────────
def bbox_mask(bbox: torch.Tensor, g: int) -> torch.Tensor:
    t = torch.arange(g, dtype=torch.float32)
    x1, y1, x2, y2 = bbox.tolist()
    ox = (torch.clamp(torch.minimum(torch.tensor(x2), (t + 1) / g) - torch.maximum(torch.tensor(x1), t / g), min=0))
    oy = (torch.clamp(torch.minimum(torch.tensor(y2), (t + 1) / g) - torch.maximum(torch.tensor(y1), t / g), min=0))
    return ((oy.view(g, 1) * ox.view(1, g)) > 0).reshape(-1).float()


def lift(dist: torch.Tensor, mask: torch.Tensor) -> float:
    d = dist.clamp(min=0)
    d = d / d.sum().clamp(min=1e-12)
    return float((d * mask).sum() / mask.mean().clamp(min=1e-6))


def pa_ahp(heat: torch.Tensor, bbox: torch.Tensor, mask: torch.Tensor, g: int) -> tuple[float, float]:
    i = int(heat.argmax())
    cx, cy = (i % g + 0.5) / g, (i // g + 0.5) / g
    x1, y1, x2, y2 = bbox.tolist()
    return float(x1 <= cx <= x2 and y1 <= cy <= y2), float((heat * mask).sum())


# ─── モデルごとの「層ごとの内部量」取得 ─────────────────────────────────────────
class _Probe:
    """GCA 入出力 (Δx) と各層後の残差ストリームを hook で集める。"""
    def __init__(self):
        self.gca_in, self.gca_out, self.layer_out, self.hooks = {}, {}, {}, []

    def add_gca(self, li: int, mod):
        self.hooks.append(mod.register_forward_pre_hook(
            lambda m, a, kw=None, li=li: self.gca_in.__setitem__(li, a[0].detach()), with_kwargs=False))
        self.hooks.append(mod.register_forward_hook(
            lambda m, a, o, li=li: self.gca_out.__setitem__(li, (o[0] if isinstance(o, tuple) else o).detach())))

    def add_layer(self, li: int, mod):
        self.hooks.append(mod.register_forward_hook(
            lambda m, a, o, li=li: self.layer_out.__setitem__(li, (o[0] if isinstance(o, tuple) else o).detach())))

    def clear(self):
        self.gca_in.clear(); self.gca_out.clear(); self.layer_out.clear()


class SteerViTWrap:
    name = "SteerViT"

    def __init__(self, ckpt: str):
        from steervit.model import SteerViT
        self.m = SteerViT.from_pretrained(ckpt, device=DEV)
        self.m.eval()
        tr = self.m.vision_model.trunk
        self.np = tr.num_prefix_tokens
        self.g = STEERVIT_IMG_SIZE // 14
        self.n_layers = len(tr.blocks)
        self.probe = _Probe()
        self.gates, self.gca_layers = {}, []
        for li, blk in enumerate(tr.blocks):
            gca = getattr(blk, "gated_cross_attn", None)
            if gca is not None:
                self.gca_layers.append(li)
                self.gates[li] = float(gca.attn_gate.detach().tanh())
                gca.cross_attn.save_attn = True
                self.probe.add_gca(li, gca)
            self.probe.add_layer(li, blk)
        self.tr = tr

    @torch.no_grad()
    def run(self, img224: torch.Tensor, text: str):
        self.probe.clear()
        x = F.interpolate(img224[None].to(DEV), size=(STEERVIT_IMG_SIZE,) * 2, mode="bicubic", align_corners=False)
        self.m.forward(x, [text])
        toks = self.m.tokenizer.convert_ids_to_tokens(self.m.tokenizer(text, truncation=True, max_length=512)["input_ids"])
        ca = {li: self.tr.blocks[li].gated_cross_attn.cross_attn.attn_map[0] for li in self.gca_layers}  # (H, Tq, L)
        return toks, ca


class TinyWrap:
    def __init__(self, name: str, ckpt: str):
        self.name = name
        self.ckpt = ckpt
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        a = c.get("args", {})
        self.m = TinySteerViT(pretrained_backbone=True, text_encoder=a.get("text_encoder", "minilm-l6"),
                              vision_encoder=a.get("vision_encoder", "dinov3_vits"),
                              gca_mask=a.get("gca_mask", False), gca_pos=a.get("gca_pos", "post"),
                              gca_blocks=a.get("gca_blocks"), gca_heads=a.get("gca_heads"),
                              connector=a.get("connector") or "linear").to(DEV)
        sd = self.m.state_dict(); sd.update(c["sv_state"]); self.m.load_state_dict(sd); self.m.eval()
        self.epoch = c.get("epoch")
        self.train_args = {k: a.get(k) for k in ("gca_pos", "gca_mask", "gca_blocks", "gca_heads", "attn_distil",
                                                  "attn_weight", "sa_weight", "ca_weight", "teacher", "out")}
        self.gca_pos = a.get("gca_pos", "post")
        vm = self.m.vision_model
        self.tr = vm.trunk
        self.np = self.tr.num_prefix_tokens
        self.g = self.m.grid_size
        self.n_layers = len(self.tr.blocks)
        gca_of = dict(vm.gca_items())
        self.gca_layers = sorted(gca_of)
        self.gates = {li: float(ca.gate.detach().tanh()) for li, ca in gca_of.items()}
        self.probe = _Probe()
        self.ca_w = {}
        for li in range(self.n_layers):
            ca = gca_of.get(li)
            # post: GCA はブロックの後 → GCA 出力 = その層の出力
            # pre : GCA はブロックの前 → ブロック出力 = その層の出力 (GCA とブロックを両方通った後で揃える)
            # GCA がないブロックはブロック出力
            self.probe.add_layer(li, ca if (ca is not None and self.gca_pos == "post") else self.tr.blocks[li])
            if ca is None:
                continue
            self.probe.add_gca(li, ca)
            # CA の重みは hook 内で同じ入力から計算し直す。forward(return_attn=True) は
            # self-attn を RoPE 非対応の関数に差し替えるため DINOv3 では特徴が変わってしまう。
            ca.register_forward_hook(self._ca_hook(li))

    def _ca_hook(self, li):
        def hook(mod, args, out):
            x, kv = args[0], args[1]
            kvp = mod.proj_kv(mod.norm_kv(kv))
            _, w = mod.attn(mod.norm_q(x), kvp, kvp, need_weights=True, average_attn_weights=False)
            self.ca_w[li] = w.detach()
        return hook

    @torch.no_grad()
    def run(self, img224: torch.Tensor, text: str):
        self.probe.clear()
        self.ca_w.clear()
        self.m.forward(img224[None].to(DEV), [text])
        toks = self.m.tokenizer.convert_ids_to_tokens(self.m.tokenizer(text, truncation=True, max_length=128)["input_ids"])
        return toks, {li: self.ca_w[li][0] for li in self.gca_layers}  # (H, Nq, L)


@torch.no_grad()
def per_sample(w, img, text, bbox):
    """1 サンプルの層ごとの量とマップを返す。"""
    toks, ca = w.run(img, text)
    g, npf = w.g, w.np
    mask = bbox_mask(bbox, g)
    content = torch.ones(len(toks), dtype=torch.bool)
    content[0] = False; content[-1] = False  # BOS/CLS と EOS/SEP
    if content.sum() == 0:
        content[:] = True
    out = {"layers": {}, "maps": {}}
    for li in range(w.n_layers):
        r, mp = {}, {}
        if li in w.gca_layers:
            xin = w.probe.gca_in[li][0, npf:].float()
            d = (w.probe.gca_out[li][0, npf:].float() - xin).norm(dim=-1)  # (N,)
            r["rel_update"] = float((d / xin.norm(dim=-1).clamp(min=1e-6)).mean())
            r["update_lift"] = lift(d.cpu(), mask)
            a = ca[li].float().mean(0)[npf:]                       # (N, L) head 平均
            a = a[:, :len(toks)]
            cmass = a[:, content.to(a.device)].sum(-1)             # (N,)
            r["ca_content"] = float(cmass.mean())
            r["ca_lift"] = lift(cmass.cpu(), mask)
            r["ca_tok"] = a.mean(0).cpu().numpy()                  # トークンごとの平均 attention
            mp["update"] = d.cpu().reshape(g, g).numpy()
            mp["ca"] = cmass.cpu().reshape(g, g).numpy()
        h = w.probe.layer_out[li][0]
        logits = w.m.lin_seg_head(w.tr.norm(h)[npf:]).squeeze(-1).float()
        heat = F.softmax(logits, -1).cpu()
        r["lens_pa"], r["lens_ahp"] = pa_ahp(heat, bbox, mask, g)
        mp["lens"] = heat.reshape(g, g).numpy()
        out["layers"][li] = r
        out["maps"][li] = mp
    out["toks"] = toks
    return out


# ─── 描画 ─────────────────────────────────────────────────────────────────────
def plot_curves(summary, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [("gate", "tanh(gate)"), ("rel_update", "‖Δx‖/‖x‖ (GCA update)"),
            ("update_lift", "update lift in bbox (1 = uniform)"), ("ca_content", "CA mass on content tokens"),
            ("ca_lift", "content-CA lift in bbox"), ("lens_pa", "logit-lens PA"), ("lens_ahp", "logit-lens AHP")]
    fig, axs = plt.subplots(2, 4, figsize=(18, 8))
    base = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf"]
    colors = [base[i % len(base)] for i in range(len(summary))]
    for ax, (k, title) in zip(axs.flat, keys):
        for c, (name, s) in zip(colors, summary.items()):
            xs = [li for li in sorted(s["layers"], key=int) if k in s["layers"][li]]
            ys = [s["layers"][li][k] for li in xs]
            ax.plot([int(x) for x in xs], ys, "o-", color=c, label=name, ms=4)
        if k.endswith("lift"):
            ax.axhline(1, color="gray", lw=0.8, ls="--")
        ax.set_title(title, fontsize=10); ax.set_xlabel("block"); ax.set_xticks(range(12)); ax.grid(alpha=0.3)
    axs.flat[0].legend(fontsize=9)
    axs.flat[-1].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_sample(img, text, bbox, results, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    im = (img * _STD + _MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
    kinds = [("update", "‖Δx‖"), ("ca", "content CA"), ("lens", "logit lens")]
    rows = [(name, k, lab) for name in results for k, lab in kinds]
    fig, axs = plt.subplots(len(rows), 13, figsize=(26, 2.1 * len(rows)))
    H, W = im.shape[:2]
    for r, (name, k, lab) in enumerate(rows):
        ax = axs[r, 0]; ax.imshow(im)
        x1, y1, x2, y2 = bbox.tolist()
        ax.add_patch(Rectangle((x1 * W, y1 * H), (x2 - x1) * W, (y2 - y1) * H, fill=False, ec="yellow", lw=1.5))
        ax.set_ylabel(f"{name}\n{lab}", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
        for li in range(12):
            ax = axs[r, li + 1]; ax.set_xticks([]); ax.set_yticks([])
            m = results[name]["maps"].get(li, {}).get(k)
            if m is None:
                ax.set_facecolor("#eeeeee"); continue
            ax.imshow(im, alpha=0.35)
            ax.imshow(m, cmap="jet", alpha=0.65, extent=(0, W, H, 0), interpolation="nearest")
            ax.add_patch(Rectangle((x1 * W, y1 * H), (x2 - x1) * W, (y2 - y1) * H, fill=False, ec="white", lw=0.8))
            if r == 0:
                ax.set_title(f"block {li}", fontsize=9)
    fig.suptitle(f'"{text}"', fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steervit-ckpt", required=True)
    p.add_argument("--tiny", action="append", default=[], help="name=ckpt (複数可)")
    p.add_argument("--dataset", default="refcoco", choices=["refcoco", "refcoco+", "refcocog"])
    p.add_argument("--split", default="val")
    p.add_argument("--coco-root", default=COCO_ROOT)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--n-vis", type=int, default=8)
    p.add_argument("--out", default="./analysis/gca")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ds = RefCOCOLocalDataset(refcoco_dir=os.path.join(args.coco_root, args.dataset), coco_root=args.coco_root,
                             split=args.split, full_img_size=224, max_samples=args.n, seed=0, fix_text=True)
    models = [SteerViTWrap(args.steervit_ckpt)] + [TinyWrap(*t.split("=", 1)) for t in args.tiny]

    agg = {w.name: {} for w in models}
    tok_stats = {w.name: {} for w in models}
    for i in range(len(ds)):
        img, bbox, text = ds[i]
        res = {}
        for w in models:
            r = per_sample(w, img, text, bbox)
            res[w.name] = r
            for li, d in r["layers"].items():
                a = agg[w.name].setdefault(li, {})
                for k, v in d.items():
                    if k == "ca_tok":
                        t = tok_stats[w.name].setdefault(li, {"first": [], "last": [], "content": []})
                        t["first"].append(float(v[0])); t["last"].append(float(v[-1]))
                        t["content"].append(float(v[1:-1].sum()) if len(v) > 2 else 0.0)
                        continue
                    a.setdefault(k, []).append(v)
        if i < args.n_vis:
            plot_sample(img, text, bbox, res, os.path.join(args.out, f"sample_{i:02d}.png"))
        if i % 100 == 0:
            print(f"  {i}/{len(ds)}", flush=True)

    summary = {}
    for w in models:
        layers = {}
        for li in range(w.n_layers):
            d = {k: float(np.mean(v)) for k, v in agg[w.name][li].items()}
            if li in w.gates:
                d["gate"] = w.gates[li]
            if li in tok_stats[w.name]:
                d["ca_first"] = float(np.mean(tok_stats[w.name][li]["first"]))
                d["ca_last"] = float(np.mean(tok_stats[w.name][li]["last"]))
            layers[str(li)] = d
        summary[w.name] = {"gca_layers": w.gca_layers, "grid": w.g, "layers": layers,
                           "ckpt": getattr(w, "ckpt", args.steervit_ckpt),
                           "epoch": getattr(w, "epoch", None),
                           "train_args": getattr(w, "train_args", None)}
    meta = {"dataset": args.dataset, "split": args.split, "n": len(ds)}
    json.dump({"meta": meta, "models": summary}, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    plot_curves(summary, os.path.join(args.out, "layer_curves.png"))

    for name, s in summary.items():
        print(f"\n== {name}")
        print("block  gate    relΔ   Δlift  CAcont CAlift CAfirst CAlast lensPA lensAHP")
        for li in sorted(s["layers"], key=int):
            d = s["layers"][li]
            f = lambda k, fmt="{:6.3f}": fmt.format(d[k]) if k in d else "   -  "
            print(f"{int(li):5d} {f('gate')} {f('rel_update')} {f('update_lift')} {f('ca_content')} "
                  f"{f('ca_lift')} {f('ca_first')} {f('ca_last')} {f('lens_pa')} {f('lens_ahp')}")


if __name__ == "__main__":
    main()
