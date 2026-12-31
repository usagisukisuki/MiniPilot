"""
ovd_heatmap.py - ヘッド直前の特徴マップをヒートマップでパッチ化する open-vocabulary 検出器 (docs/ovd.md)

  1. 画像 (S×S) + テキスト → 凍結 MiniPilot を 1 回だけ通す → ヘッド直前の特徴マップ (g×g) とヒートマップ
  2. 特徴マップのパッチ化: ヒートマップが反応した部分は 1×1 マスのまま (細かい)、外側は 2×2、さらに外側は 4×4 マスを
     平均して 1 トークンにまとめる (大きい)。画像の切り出しや 2 回目のエンコードはしない
  3. トークン (位置と大きさつき) → FovealDETRDecoder → box とスコア (学習するのはここだけ)

反応した部分が複数あれば全部細かくなるので、デコーダもプロンプト 1 つにつき 1 回でよい。
デコーダの座標の原点 (fixation) はヒートマップの最大のピーク。
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from foveal_detr_decoder import FovealDETRDecoder
from model import bbox_to_patch_dist, presence_score
from ovd import FovealPilotEncoder


class HeatmapPatchEncoder(FovealPilotEncoder):
    """levels: まとめる段数 (3 なら 1×1 / 2×2 / 4×4 マス)。thr: 最大値に対する比がこれを超えたマスを「反応した」とする。
    dilate: 反応した領域を何マス広げるか (物体の縁も細かく残すため)。"""

    def __init__(self, base, size: int = 448, levels: int = 3, thr: float = 0.1, dilate: int = 1):
        base.img_size = size                                    # 位置は RoPE なので、入力サイズを変えても補間は要らない
        super().__init__(base, canvas=size)
        g = size // 16
        assert size % 16 == 0 and g % 2 ** (levels - 1) == 0, "マスの数が一番大きいパッチで割り切れない"
        self.coarse_grid, self.levels, self.thr, self.dilate = g, levels, thr, dilate
        c = (torch.arange(g) + 0.5) * 16
        yy, xx = torch.meshgrid(c, c, indexing="ij")
        self.register_buffer("coarse_xy", torch.stack([xx, yy], -1).view(-1, 2), persistent=False)

    @property
    def fov(self) -> float:
        return 2.0 * self.canvas                                # 画像全体を見ているので、視野の外の GT はない

    def patchify(self, f: torch.Tensor, z: torch.Tensor):
        """特徴マップ (B, g², d) とロジット (B, g²) → (トークン (B, N, d), 中心 (B, N, 2), 一辺 (B, N), padding (B, N))。"""
        B, g, d = f.shape[0], self.coarse_grid, f.shape[-1]
        fmap = f.float().transpose(1, 2).reshape(B, d, g, g)
        z = z.detach().view(B, 1, g, g)                         # 分け方には勾配を流さない
        hot = (z - z.amax((2, 3), keepdim=True)).exp()
        hot = (hot > self.thr).float()
        if self.dilate:
            hot = F.max_pool2d(hot, 2 * self.dilate + 1, 1, self.dilate)
        toks, use, xys, sizes = [], [], [], []
        alive = None                                            # この段のブロックのうち、上の段でまとめられていないもの
        for k in reversed(range(self.levels)):
            s = 2 ** k
            n = g // s
            t = F.avg_pool2d(fmap, s) if s > 1 else fmap
            h = F.max_pool2d(hot, s) > 0 if s > 1 else hot > 0
            alive = torch.ones_like(h) if alive is None else alive.repeat_interleave(2, 2).repeat_interleave(2, 3)
            keep = alive & ~h if k else alive                   # 反応がなければここで 1 トークンにする
            alive = alive & h
            c = (torch.arange(n, device=f.device) + 0.5) * 16 * s
            yy, xx = torch.meshgrid(c, c, indexing="ij")
            toks.append(t.flatten(2).transpose(1, 2)), use.append(keep.flatten(1))
            xys.append(torch.stack([xx, yy], -1).view(-1, 2)), sizes.append(torch.full((n * n,), 16.0 * s, device=f.device))
        tok, use, xy, size = torch.cat(toks, 1), torch.cat(use, 1), torch.cat(xys), torch.cat(sizes)
        cnt = use.sum(1)
        N = int(cnt.max())
        idx = use.int().argsort(dim=1, descending=True, stable=True)[:, :N]      # 使うトークンを前に詰める
        pad = torch.arange(N, device=f.device)[None] >= cnt[:, None]
        tok = tok.gather(1, idx[..., None].expand(-1, -1, d)).masked_fill(pad[..., None], 0)
        return tok, xy[idx], size[idx], pad


class HeatmapPilotDetector(nn.Module):
    """ovd.FovealPilotDetector と同じ呼び方 (forward / detect)。"""

    def __init__(self, base, size: int = 448, levels: int = 3, thr: float = 0.1, dilate: int = 1, d: int = 256,
                 heads: int = 8, num_layers: int = 3, ffn: int = 512, num_select: int = 30):
        super().__init__()
        self.train_enc = False
        self.enc = HeatmapPatchEncoder(base, size, levels, thr, dilate)
        self.dec = FovealDETRDecoder(in_dim=base.vision_model.trunk.embed_dim, d=d, heads=heads, num_layers=num_layers,
                                     ffn=ffn, num_classes=1, num_select=num_select)

    def unfreeze_encoder(self) -> list[nn.Parameter]:
        """MiniPilot の GCA とヘッドを学習できるようにする (DINOv3・テキスト側・connector は凍結のまま)。"""
        self.train_enc = True
        ps = [p for m in (*self.enc.gcas.values(), self.enc.base.lin_seg_head) for p in m.parameters()]
        for p in ps:
            p.requires_grad_(True)
        return ps

    def enc_state(self) -> dict:
        return {k: v for k, v in self.enc.base.state_dict().items() if "gated_cross_attn" in k or "lin_seg_head" in k}

    def load_enc_state(self, sd: dict):
        assert sd.keys() == self.enc_state().keys()
        self.enc.base.load_state_dict(sd, strict=False)

    def decode(self, f, z, fix) -> dict:
        with torch.autocast("cuda", enabled=False):
            tok, xy, size, pad = self.enc.patchify(f, z)
            return self.dec(tok, xy, size, fix.float(), fix.new_full((len(fix),), 16.0).float(), pad_mask=pad)

    def forward(self, canvas, texts: list[str], fix_jitter: float = 0.0):
        """→ (デコーダの出力, 原点, presence スコア)。fix_jitter は原点だけをずらす (パッチ化は変わらない)。"""
        e = self.enc
        with torch.no_grad():
            kv, kp = e.encode_text(texts)
            low = e.coarse_lower(canvas)
        with contextlib.nullcontext() if self.train_enc else torch.no_grad():
            f, z = e.coarse_upper(low, kv, kp)
        self.last_logits = z                                    # encoder_loss 用
        with torch.no_grad():
            fix = e.peaks(z, 1)[0][:, 0]
            if fix_jitter > 0:
                fix = (fix + (torch.rand_like(fix) * 2 - 1) * fix_jitter).clamp(0, e.canvas)
        return self.decode(f, z, fix), fix, presence_score(z, e.base.presence_topk)

    @torch.no_grad()
    def detect(self, canvas, kv, kv_pad, n_fix: int = 1, presence_thr: float = 0.05, chunk: int = 256) -> dict:
        """1 枚 (3, S, S) を C 個のプロンプトで検出する。n_fix は使わない (呼び方をそろえるため)。"""
        e, C = self.enc, kv.shape[0]
        low = e.coarse_lower(canvas[None])
        out = {"boxes": [canvas.new_zeros(0, 4)], "scores": [canvas.new_zeros(0)],
               "cls": [torch.zeros(0, dtype=torch.long, device=canvas.device)]}
        for c in torch.arange(C, device=canvas.device).split(chunk):
            f, z = e.coarse_upper(low.expand(len(c), -1, -1), kv[c], None if kv_pad is None else kv_pad[c])
            pres = presence_score(z, e.base.presence_topk).sigmoid()
            k = (pres > presence_thr).nonzero().squeeze(1)
            if len(k) == 0:
                continue
            o = self.decode(f[k], z[k], e.peaks(z[k], 1)[0][:, 0])
            s = o["pred_logits"].squeeze(-1).sigmoid() * pres[k, None]
            out["boxes"].append((o["pred_boxes_xyxy"] / e.canvas).clamp(0, 1).flatten(0, 1))
            out["scores"].append(s.flatten()), out["cls"].append(c[k][:, None].expand_as(s).flatten())
        return {k: torch.cat(v) for k, v in out.items()}


def encoder_loss(z: torch.Tensor, gt: torch.Tensor, n_gt: torch.Tensor, grid: int, topk: int = 0):
    """ロジット (B, g²)、正解 (B, G, 4) 相対 xyxy → (ヒートマップの CE、presence の BCE)。
    CE の目標は、全部の box の和が各パッチを覆う面積の割合を合計 1 にしたもの。写っていない組には CE をかけない。"""
    z, (B, G) = z.float(), gt.shape[:2]
    used = torch.arange(G, device=gt.device)[None] < n_gt[:, None]
    d = bbox_to_patch_dist(gt.reshape(-1, 4), grid).view(B, G, -1)
    d = (d / d.amax(-1, keepdim=True).clamp(min=1e-8) * used[..., None]).amax(1)      # box ごとに最大 1 → box の和集合
    has = d.sum(-1) > 0
    ce = -(d / d.sum(-1, keepdim=True).clamp(min=1e-8) * z.log_softmax(-1)).sum(-1)
    bce = F.binary_cross_entropy_with_logits(presence_score(z, topk), (n_gt > 0).float())
    return (ce * has).sum() / has.sum().clamp(min=1), bce
