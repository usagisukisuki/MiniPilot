"""
ovd.py - MiniPilot を凍結エンコーダに使う open-vocabulary 検出器 (FovealPilotDetector)

  1. 粗い段  : 画像全体 (224px) + テキスト → MiniPilot → ヒートマップと presence。ピークを注視点にする
  2. 中心窩  : 注視点のまわりを、中心ほど細かい同心のパッチ (16 / 32 / 64 px、canvas 512px 上) に切り、
               同じ凍結 MiniPilot (DINOv3 + GCA) に通す → テキストで条件づけたトークン
  3. デコーダ: 中心窩トークン (+ 粗い段の 196 トークン) → FovealDETRDecoder → box とスコア (学習するのはここだけ)

テキストはエンコーダの GCA で入るので、デコーダは「プロンプトの物体か」の 1 クラス分類になり、語彙に依存しない。
座標はすべて canvas (画像を縦横比を無視して S×S に縮めたもの、MiniPilot の前処理と同じ) の画素。
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from foveal_detr_decoder import FovealDETRDecoder, rel_to_xyxy
from model import presence_score


# ─── エンコーダ ────────────────────────────────────────────────────────────────

class FovealPilotEncoder(nn.Module):
    """凍結した MiniPilot (dinov3_vits, gca_pos=pre) を、任意の位置・大きさのパッチの集合に使えるようにしたもの。"""

    def __init__(self, base, canvas: int = 512, patch: int = 16, n: int = 8, levels: int = 3):
        super().__init__()
        vm = base.vision_model
        t = vm.trunk
        assert vm.gca_pre and t.pos_embed is None and t.rope is not None, "DINOv3 + gca_pos=pre のみ対応"
        assert n % 4 == 0, "n は 4 の倍数 (リングがひとつ内側の窓とぴったり合うため)"
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.canvas, self.patch, self.n, self.levels = canvas, patch, n, levels
        self.npt = t.num_prefix_tokens
        self.gcas = dict(vm.gca_items())
        self.first_gca = min(self.gcas)          # これより前のブロックはテキストに依存しない
        self.coarse_grid = base.grid_size

        # 段 k の窓 = n×n 個の (patch·2^k) px パッチ。k > 0 は中央の n/2 × n/2 (= 段 k-1 の窓) を除いたリング
        cell = torch.stack(torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij"), -1).view(-1, 2)
        inner = ((cell >= n // 4) & (cell < n - n // 4)).all(-1)
        off, size = [], []
        for k in range(levels):
            keep = torch.ones(n * n, dtype=torch.bool) if k == 0 else ~inner
            self.register_buffer(f"keep{k}", keep.nonzero().squeeze(1), persistent=False)
            p = patch * 2 ** k
            off.append((cell[keep].flip(-1).float() + 0.5 - n / 2) * p)     # (x, y)
            size.append(torch.full((int(keep.sum()),), float(p)))
        self.register_buffer("tok_off", torch.cat(off), persistent=False)
        self.register_buffer("tok_size", torch.cat(size), persistent=False)
        g = self.coarse_grid
        c = (torch.arange(g) + 0.5) * canvas / g
        yy, xx = torch.meshgrid(c, c, indexing="ij")
        self.register_buffer("coarse_xy", torch.stack([xx, yy], -1).view(-1, 2), persistent=False)

    @property
    def fov(self) -> float:
        """一番外側の窓の一辺 (canvas px)。"""
        return float(self.n * self.patch * 2 ** (self.levels - 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    # ── 部品 ──────────────────────────────────────────────────────────────────
    def encode_text(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """テキスト → GCA の key / value (B, L, d) と padding mask (True = padding)。"""
        b = self.base
        tok = b.tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        tok = {k: v.to(self.tok_off.device) for k, v in tok.items()}
        kv = b.connector(b.text_model(**tok).last_hidden_state)
        return kv, (tok["attention_mask"] == 0) if b.gca_mask else None

    def rope(self, xy: torch.Tensor) -> torch.Tensor:
        """トークンの中心 (..., N, 2) (x, y) → DINOv3 の RoPE (..., N, 2·head_dim)。画像の両端が -1 / +1。"""
        r = self.base.vision_model.trunk.rope
        coords = 2 * xy.float().flip(-1) / self.canvas - 1                   # (y, x)
        ang = (2 * math.pi * coords[..., None] / r.periods.float()).flatten(-2)
        ang = torch.cat([ang, ang], -1) if r.rotate_half else ang.repeat_interleave(2, -1)
        return torch.cat([ang.sin(), ang.cos()], -1)

    def _prefix(self, x: torch.Tensor) -> torch.Tensor:
        t, B = self.base.vision_model.trunk, x.shape[0]
        pre = [p.expand(B, -1, -1) for p in (t.cls_token, t.reg_token) if p is not None]
        return t.norm_pre(torch.cat([*pre, x], 1))

    def _embed(self, img: torch.Tensor) -> torch.Tensor:
        pe = self.base.vision_model.trunk.patch_embed
        return pe.norm(pe.proj(img).flatten(2).transpose(1, 2))

    def lower(self, x, rope, mask=None):
        """最初の GCA より前のブロック (テキストに依存しない)。"""
        for blk in self.base.vision_model.trunk.blocks[:self.first_gca]:
            x = blk(x, rope=rope, attn_mask=mask)
        return x

    def upper(self, x, rope, kv, kv_pad, mask=None):
        """GCA のあるブロック → 正規化したトークン (prefix を除く)。"""
        t = self.base.vision_model.trunk
        for i in range(self.first_gca, len(t.blocks)):
            if i in self.gcas:
                x = self.gcas[i](x, kv, key_padding_mask=kv_pad)
            x = t.blocks[i](x, rope=rope, attn_mask=mask)
        return t.norm(x)[:, self.npt:]

    # ── 粗い段 ────────────────────────────────────────────────────────────────
    def coarse_lower(self, canvas: torch.Tensor) -> torch.Tensor:
        s = self.base.img_size
        img = F.interpolate(canvas, size=(s, s), mode="bicubic", antialias=True, align_corners=False)
        return self.lower(self._prefix(self._embed(img)), self.rope(self.coarse_xy))

    def coarse_upper(self, x, kv, kv_pad) -> tuple[torch.Tensor, torch.Tensor]:
        """→ (トークン (B, g², d), ロジット (B, g²))。"""
        f = self.upper(x, self.rope(self.coarse_xy), kv, kv_pad)
        return f, self.base.lin_seg_head(f).squeeze(-1).float()

    # ── 中心窩 ────────────────────────────────────────────────────────────────
    def foveal(self, canvas: torch.Tensor, fix: torch.Tensor, kv, kv_pad):
        """canvas (B, 3, S, S)、注視点 (B, 2) → (トークン (B, N, d), 中心 (B, N, 2), padding (B, N))。
        中心が画像の外にあるパッチは padding として attention から外す。"""
        B, S, m = canvas.shape[0], self.canvas, self.n * 16
        r = torch.arange(m, device=canvas.device) + 0.5 - m / 2
        tok = []
        for k in range(self.levels):
            step = self.patch / 16 * 2 ** k                                   # 出力 1 画素 = canvas の step 画素
            pool = max(1, int(step))
            src = canvas if pool == 1 else F.avg_pool2d(canvas, pool)
            gx = 2 * (fix[:, 0, None] + r * step) / S - 1
            gy = 2 * (fix[:, 1, None] + r * step) / S - 1
            grid = torch.stack([gx[:, None, :].expand(B, m, m), gy[:, :, None].expand(B, m, m)], -1)
            win = F.grid_sample(src.float(), grid.float(), mode="bilinear", padding_mode="zeros", align_corners=False)
            tok.append(self._embed(win)[:, getattr(self, f"keep{k}")])
        xy = fix[:, None] + self.tok_off
        pad = ~((xy >= 0) & (xy <= S)).all(-1)
        x = self._prefix(torch.cat(tok, 1))
        keep = torch.cat([torch.ones(B, self.npt, dtype=torch.bool, device=pad.device), ~pad], 1)[:, None, None]
        rope = self.rope(xy)[:, None]
        return self.upper(self.lower(x, rope, keep), rope, kv, kv_pad, keep), xy, pad

    def peaks(self, z: torch.Tensor, m: int) -> tuple[torch.Tensor, torch.Tensor]:
        """ロジット (B, g²) → 高い順に m 個の局所ピークの位置 (B, m, 2) と有効 (B, m)。
        位置はピークの 3×3 近傍の重心 (パッチより細かい位置)。最大のピークは常に有効。"""
        B, g = z.shape[0], self.coarse_grid
        h = z.view(B, 1, g, g)
        p = z.softmax(-1)
        is_peak = (h == F.max_pool2d(h, 3, 1, 1)).view(B, -1)
        v, i = p.masked_fill(~is_peak, -1).topk(m, -1)
        ok = (v > 0.1 * v[:, :1])
        ok[:, 0] = True
        xy = self.coarse_xy
        near = (xy[:, None] - xy[None]).abs().amax(-1) < 1.5 * self.canvas / g   # (g², g²)
        w = p[:, None] * near[i]
        return (w @ xy) / w.sum(-1, keepdim=True).clamp(min=1e-8), ok


# ─── 検出器 ────────────────────────────────────────────────────────────────────

class FovealPilotDetector(nn.Module):
    """use_fovea / use_coarse: デコーダに渡すトークン (アブレーション用。両方 False は不可)。"""

    def __init__(self, base, canvas: int = 512, patch: int = 16, n: int = 8, levels: int = 3,
                 use_fovea: bool = True, use_coarse: bool = True, d: int = 256, heads: int = 8,
                 num_layers: int = 3, ffn: int = 512, num_select: int = 30):
        super().__init__()
        assert use_fovea or use_coarse
        self.enc = FovealPilotEncoder(base, canvas, patch, n, levels)
        self.use_fovea, self.use_coarse = use_fovea, use_coarse
        self.dec = FovealDETRDecoder(in_dim=base.vision_model.trunk.embed_dim, d=d, heads=heads, num_layers=num_layers,
                                     ffn=ffn, num_classes=1, num_select=num_select)

    def decode(self, canvas, fix, coarse, kv, kv_pad) -> dict:
        """canvas (B, 3, S, S)、注視点 (B, 2)、粗い段のトークン (B, g², d) → デコーダの出力。"""
        e, B = self.enc, fix.shape[0]
        toks, xys, sizes, pads = [], [], [], []
        if self.use_fovea:
            with torch.no_grad():
                f, xy, pad = e.foveal(canvas, fix, kv, kv_pad)
            toks.append(f), xys.append(xy), pads.append(pad), sizes.append(e.tok_size.expand(B, -1))
        if self.use_coarse:
            n = coarse.shape[1]
            toks.append(coarse), xys.append(e.coarse_xy.expand(B, -1, -1))
            sizes.append(e.tok_size.new_full((B, n), e.canvas / e.coarse_grid))
            pads.append(torch.zeros(B, n, dtype=torch.bool, device=fix.device))
        with torch.autocast("cuda", enabled=False):
            pad = torch.cat(pads, 1)
            tok = torch.cat(toks, 1).float().masked_fill(pad[..., None], 0)
            return self.dec(tok, torch.cat(xys, 1).float(), torch.cat(sizes, 1).float(), fix.float(),
                            fix.new_full((B,), float(e.patch)).float(), pad_mask=pad)

    def forward(self, canvas, texts: list[str], fix_jitter: float = 0.0) -> tuple[dict, torch.Tensor, torch.Tensor]:
        """学習用: プロンプト 1 つにつき注視点 1 つ → (デコーダの出力, 注視点, presence スコア)。
        fix_jitter > 0 なら、3 つまでのピークから 1 つを選び、さらに ±fix_jitter px ずらす。"""
        e = self.enc
        with torch.no_grad():
            kv, kp = e.encode_text(texts)
            coarse, z = e.coarse_upper(e.coarse_lower(canvas), kv, kp)
            pk, ok = e.peaks(z, 3 if fix_jitter > 0 else 1)
            pick = torch.multinomial(ok.float(), 1).squeeze(1)
            fix = pk[torch.arange(len(pk), device=pk.device), pick]
            if fix_jitter > 0:
                fix = (fix + (torch.rand_like(fix) * 2 - 1) * fix_jitter).clamp(0, e.canvas)
        return self.decode(canvas, fix, coarse, kv, kp), fix, presence_score(z, self.enc.base.presence_topk)

    @torch.no_grad()
    def detect(self, canvas: torch.Tensor, kv, kv_pad, n_fix: int = 3, presence_thr: float = 0.05,
               chunk: int = 256) -> dict:
        """1 枚の canvas (3, S, S) を C 個のプロンプト全部で検出する。
        → boxes (M, 4) xyxy 相対座標、scores (M,) = σ(cls)·σ(s)、cls (M,) (プロンプト番号)。NMS はしない。"""
        e, C = self.enc, kv.shape[0]
        coarse, z = e.coarse_upper(e.coarse_lower(canvas[None]).expand(C, -1, -1), kv, kv_pad)
        pres = presence_score(z, e.base.presence_topk).sigmoid()
        pk, ok = e.peaks(z, n_fix)
        ci, fi = (ok & (pres > presence_thr)[:, None]).nonzero(as_tuple=True)
        out = {"boxes": [], "scores": [], "cls": []}
        for c, f in zip(ci.split(chunk), fi.split(chunk)):
            if len(c) == 0:
                continue
            o = self.decode(canvas[None].expand(len(c), -1, -1, -1), pk[c, f], coarse[c], kv[c],
                            None if kv_pad is None else kv_pad[c])
            s = o["pred_logits"].squeeze(-1).sigmoid() * pres[c, None]
            out["boxes"].append((o["pred_boxes_xyxy"] / e.canvas).clamp(0, 1).flatten(0, 1))
            out["scores"].append(s.flatten())
            out["cls"].append(c[:, None].expand_as(s).flatten())
        empty = {"boxes": (0, 4), "scores": (0,), "cls": (0,)}
        return {k: torch.cat(v) if v else canvas.new_zeros(empty[k]) for k, v in out.items()}


# ─── 損失 ──────────────────────────────────────────────────────────────────────

def pair_iou(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """broadcast できる xyxy の組 → (IoU, GIoU)。"""
    area = lambda x: (x[..., 2:] - x[..., :2]).clamp(min=0).prod(-1)
    inter = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp(min=0).prod(-1)
    union = area(a) + area(b) - inter
    hull = (torch.maximum(a[..., 2:], b[..., 2:]) - torch.minimum(a[..., :2], b[..., :2])).clamp(min=0).prod(-1)
    iou = inter / union.clamp(min=1e-9)
    return iou, iou - (hull - union) / hull.clamp(min=1e-9)


def _cxcywh(b: torch.Tensor) -> torch.Tensor:
    return torch.cat([(b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], -1)


class DetCriterion(nn.Module):
    """Hungarian matching + varifocal (マッチした予測の目標 = IoU) + L1 + GIoU。

    gt_boxes (B, G, 4) は相対 xyxy、gt_state (B, G): 1 = 正解、2 = 無視 (中心が視野の外)、0 = 空き。
    無視の box と IoU > 0.5 で重なる、マッチしなかった予測は分類の損失から外す。"""

    def __init__(self, canvas: int, w_cls: float = 1.0, w_l1: float = 5.0, w_giou: float = 2.0):
        super().__init__()
        self.canvas, self.w = canvas, (w_cls, w_l1, w_giou)

    def _one(self, out: dict, fix, base, gt, state, n_pos: float, valid=None) -> tuple[torch.Tensor, ...]:
        logit = out["pred_logits"].squeeze(-1)                                 # (B, Q)
        box = rel_to_xyxy(out["pred_boxes_rel"], fix, base) / self.canvas
        iou, giou = pair_iou(box[:, :, None], gt[:, None])                     # (B, Q, G)
        with torch.no_grad():
            p = logit.sigmoid()
            cls = 0.25 * (1 - p) ** 2 * -(p + 1e-8).log() - 0.75 * p ** 2 * -(1 - p + 1e-8).log()
            l1 = (_cxcywh(box)[:, :, None] - _cxcywh(gt)[:, None]).abs().sum(-1)
            cost = 2 * cls[..., None] + 5 * l1 - 2 * giou
            if valid is not None:
                cost = cost.masked_fill(~valid[..., None], 1e6)
            cost, pos = cost.nan_to_num(1e6).cpu().numpy(), (state == 1).cpu().numpy()
            bi, qi, gi = [], [], []
            for b in np.flatnonzero(pos.any(1)):
                g = np.flatnonzero(pos[b])
                q, k = linear_sum_assignment(cost[b][:, g])
                bi.append(np.full(len(q), b)), qi.append(q), gi.append(g[k])
            idx = [torch.from_numpy(np.concatenate(v) if v else np.zeros(0, dtype=np.int64)).to(logit.device)
                   for v in (bi, qi, gi)]
            bi, qi, gi = idx
            tgt = torch.zeros_like(logit)
            tgt[bi, qi] = iou[bi, qi, gi].clamp(0, 1)
            matched = torch.zeros_like(logit, dtype=torch.bool)
            matched[bi, qi] = True
            ign = ((iou > 0.5) & (state == 2)[:, None]).any(-1) & ~matched
            w = torch.where(matched, tgt, 0.75 * p ** 2).masked_fill(ign, 0)
            if valid is not None:
                w = w.masked_fill(~valid, 0)
        l_cls = (F.binary_cross_entropy_with_logits(logit, tgt, reduction="none") * w).sum() / n_pos
        mb, mg = box[bi, qi], gt[bi, gi]
        l_l1 = (_cxcywh(mb) - _cxcywh(mg)).abs().sum() / n_pos
        l_giou = (1 - giou[bi, qi, gi]).sum() / n_pos
        return l_cls, l_l1, l_giou, tgt[matched].mean() if len(bi) else logit.new_zeros(())

    def forward(self, out: dict, fix, base_size: float, gt, state, valid=None) -> tuple[torch.Tensor, dict]:
        """valid (B, N): enc_outputs のトークンのうち padding でないもの。"""
        n_pos = max(1.0, float((state == 1).sum()))
        base = fix.new_full((fix.shape[0],), base_size)
        total, log = 0.0, {}
        outs = [("dec", out, None)] + [(f"aux{i}", o, None) for i, o in enumerate(out.get("aux_outputs", []))]
        if "enc_outputs" in out:
            outs.append(("enc", out["enc_outputs"], valid))
        for name, o, v in outs:
            c, l, g, miou = self._one(o, fix, base, gt, state, n_pos, v)
            total = total + self.w[0] * c + self.w[1] * l + self.w[2] * g
            if name in ("dec", "enc"):
                log.update({f"{name}_cls": c.detach(), f"{name}_l1": l.detach(), f"{name}_giou": g.detach(),
                            f"{name}_iou": miou.detach()})
        return total, log


def gt_state(gt: torch.Tensor, n_gt: torch.Tensor, fix: torch.Tensor, canvas: int, fov: float) -> torch.Tensor:
    """中心が視野 (注視点を中心とする一辺 fov の正方形) に入る GT = 1、外 = 2、空き = 0。"""
    c = (gt[..., :2] + gt[..., 2:]) / 2 * canvas
    seen = ((c - fix[:, None]).abs() <= fov / 2).all(-1)
    used = torch.arange(gt.shape[1], device=gt.device)[None] < n_gt[:, None]
    return torch.where(used, torch.where(seen, 1, 2), 0)
