"""
model.py - TinySteerViT + HeatmapSoftCELoss

学習構成:
  Teacher (sv_teacher, 完全凍結, SteerViT pretrained):
    texts → RoBERTa 全トークン → sv_teacher → patch 分布  [勾配なし]

  Student (sv, TinySteerViT):
    texts → DistilRoBERTa (frozen) → connector (学習) → GatedCrossAttn (学習)
         → vit_tiny_patch16_224 (frozen) → lin_seg_head (学習) → patch logits

  Loss: SoftCE(student_logits, teacher_soft)
"""

from __future__ import annotations

import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

STEERVIT_CKPT = (
    "/home/kato/.cache/huggingface/hub/models--JonaRuthardt--SteerViT/"
    "snapshots/cdc29ddb5ddb8cfb6c0194c461eba14309b5afc7/steervit_dinov2_base.pth"
)

STEERVIT_IMG_SIZE = 336
STEERVIT_GRID     = 24   # 24×24 = 576 patches (DINOv2-base / 14px patch / 336px)

TINY_VIT_MODEL    = "vit_tiny_patch16_224"
TINY_VIT_IMG_SIZE = 224
TINY_VIT_GRID     = 14   # 14×14 = 196 patches (16px patch / 224px)
TINY_VIT_DIM      = 192  # ViT-Tiny embed_dim

FASTVIT_T8_MODEL      = "fastvit_t8.apple_dist_in1k"
FASTVIT_T8_IMG_SIZE   = 256
FASTVIT_T8_GRID       = 8    # 8×8 = 64 patches (stride 32 / 256px)
FASTVIT_T8_DIM        = 768  # final embed_dim (after final_conv)
FASTVIT_T8_EMBED_DIMS = (48, 96, 192, 384)  # per-stage dims (before final_conv)

EFFICIENTFORMERV2_S0_MODEL      = "efficientformerv2_s0.snap_dist_in1k"
EFFICIENTFORMERV2_S0_IMG_SIZE   = 224
EFFICIENTFORMERV2_S0_GRID       = 7    # 7×7 = 49 patches (stride 32 / 224px)
EFFICIENTFORMERV2_S0_DIM        = 176  # final embed_dim (last stage output)
EFFICIENTFORMERV2_S0_EMBED_DIMS = (32, 48, 96, 176)  # per-stage dims

MOBILEVIT_XXS_MODEL      = "mobilevit_xxs"
MOBILEVIT_XXS_IMG_SIZE   = 256
MOBILEVIT_XXS_GRID       = 8    # 8×8 = 64 patches (stride 32 / 256px)
MOBILEVIT_XXS_DIM        = 320  # final embed_dim (after final_conv)
MOBILEVIT_XXS_EMBED_DIMS = (16, 24, 48, 64, 80)  # per-stage dims (5 stages)

# DINOv3 ViT-S/16: 16px patch × 224px → 14×14 = 196 patches
DINOV3_VITS_MODEL    = "vit_small_patch16_dinov3.lvd1689m"
DINOV3_VITS_IMG_SIZE = 224
DINOV3_VITS_GRID     = 14   # 14×14 = 196 patches (16px patch / 224px)
DINOV3_VITS_DIM      = 384  # ViT-S embed_dim

D_TEXT_DISTILROBERTA = 768   # 後方互換用

# ─── Vision encoder registry ─────────────────────────────────────────────────
VISION_ENCODERS: dict[str, dict] = {
    "vit_tiny": {
        "img_size": TINY_VIT_IMG_SIZE,
        "grid":     TINY_VIT_GRID,
        "dim":      TINY_VIT_DIM,
    },
    "fastvit_t8": {
        "img_size": FASTVIT_T8_IMG_SIZE,
        "grid":     FASTVIT_T8_GRID,
        "dim":      FASTVIT_T8_DIM,
    },
    "efficientformerv2_s0": {
        "img_size": EFFICIENTFORMERV2_S0_IMG_SIZE,
        "grid":     EFFICIENTFORMERV2_S0_GRID,
        "dim":      EFFICIENTFORMERV2_S0_DIM,
    },
    "mobilevit_xxs": {
        "img_size": MOBILEVIT_XXS_IMG_SIZE,
        "grid":     MOBILEVIT_XXS_GRID,
        "dim":      MOBILEVIT_XXS_DIM,
    },
    "dinov3_vits": {
        "img_size": DINOV3_VITS_IMG_SIZE,
        "grid":     DINOV3_VITS_GRID,
        "dim":      DINOV3_VITS_DIM,
    },
}

# ─── Text encoder registry ────────────────────────────────────────────────────
# key: --text-encoder の値  →  hf_id: HuggingFace model ID,  d_text: hidden_size
TEXT_ENCODERS: dict[str, dict] = {
    "distilroberta": {
        "hf_id":  "distilbert/distilroberta-base",
        "d_text": 768,
    },
    "tinybert-l6": {
        "hf_id":  "huawei-noah/TinyBERT_General_6L_768D",
        "d_text": 768,
    },
    "tinybert-l4": {
        "hf_id":  "huawei-noah/TinyBERT_General_4L_312D",
        "d_text": 312,
    },
    "minilm-l6": {
        "hf_id":  "sentence-transformers/all-MiniLM-L6-v2",
        "d_text": 384,
    },
}


# ─── Self-attn capture (CLS→patch) ─────────────────────────────────────────────
def _attn_qk(self, x: torch.Tensor, rope=None) -> tuple[torch.Tensor, torch.Tensor]:
    """timm の Attention / EvaAttention と同じ手順で q, k を計算する (B, H, N, d)。
    EvaAttention (DINOv3) の q/k/v 個別 bias と RoPE (prefix token 以外に適用) にも対応。"""
    B, N, _ = x.shape
    if getattr(self, "qkv", None) is not None:
        if getattr(self, "q_bias", None) is not None:
            qkv_bias = torch.cat((self.q_bias, self.k_bias, self.v_bias))
            if getattr(self, "qkv_bias_separate", False):
                qkv = self.qkv(x) + qkv_bias
            else:
                qkv = F.linear(x, weight=self.qkv.weight, bias=qkv_bias)
        else:
            qkv = self.qkv(x)
        q, k, _ = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
    else:
        q = self.q_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)
    q, k = self.q_norm(q), self.k_norm(k)
    if rope is not None:
        from timm.layers import apply_rot_embed_cat
        npt  = self.num_prefix_tokens
        half = getattr(self, "rotate_half", False)
        q = torch.cat([q[:, :, :npt], apply_rot_embed_cat(q[:, :, npt:], rope, half=half)], dim=2)
        k = torch.cat([k[:, :, :npt], apply_rot_embed_cat(k[:, :, npt:], rope, half=half)], dim=2)
    return q, k


def _sa_capture_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """attn.forward の差し替え: 出力は元の forward そのまま。加えて CLS query 行の
    attention (B, H, 1, N) を self._captured_sa に保存する (勾配あり、O(N) メモリ)。"""
    out = self._orig_forward(x, *args, **kwargs)
    q, k = _attn_qk(self, x, kwargs.get("rope"))
    scale = getattr(self, "scale", q.shape[-1] ** -0.5)
    self._captured_sa = ((q[:, :, :1, :] * scale) @ k.transpose(-2, -1)).float().softmax(dim=-1)
    return out


def _patch_sa_capture(attn: nn.Module) -> None:
    attn._orig_forward = attn.forward
    attn.forward = types.MethodType(_sa_capture_forward, attn)


def _unpatch_sa_capture(attn: nn.Module):
    sa = getattr(attn, "_captured_sa", None)
    attn.forward = attn._orig_forward
    del attn._orig_forward
    attn._captured_sa = None
    return sa


# ─── Attention map → patch 上の分布 ────────────────────────────────────────────
def sa_cls_dist(sa: torch.Tensor, num_prefix: int) -> torch.Tensor:
    """(B, H, 1, N_all) CLS 行 → head 平均・patch のみ・正規化 (B, N_patch)。"""
    v = sa[:, :, 0, num_prefix:].float().mean(dim=1)
    return v / v.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def ca_content_dist(ca: torch.Tensor, num_prefix: int, text_mask: torch.Tensor) -> torch.Tensor:
    """(B, H, N_q, L) patch→text の CA → 各 patch が「内容語」に向けた attention 量の分布 (B, N_patch)。
    text 方向の softmax なので token 平均は全 patch で 1/L になり情報がない。代わりに先頭 (CLS/<s>)・
    末尾 (SEP/</s>)・padding を除いた token への質量を patch ごとに取り、patch 上で正規化する。
    text_mask: (B, L) bool, True = 有効 token。tokenizer が違う教師・生徒でも比べられる。"""
    a = ca[:, :, num_prefix:, :].float().mean(dim=1)                  # (B, N, L)
    content = text_mask.clone().bool()
    content[:, 0] = False
    eos = text_mask.long().sum(dim=-1) - 1
    content[torch.arange(content.shape[0], device=content.device), eos] = False
    m = (a * content[:, None, :].to(a.dtype)).sum(dim=-1)              # (B, N)
    return m / m.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def align_dist(t: torch.Tensor, grid: int) -> torch.Tensor:
    """(B, tg*tg) 分布 → (B, grid*grid) bilinear 補間・再正規化。"""
    tg = int(round(t.shape[-1] ** 0.5))
    if tg == grid:
        return t
    B = t.shape[0]
    t = F.interpolate(t.reshape(B, 1, tg, tg).float(), size=(grid, grid), mode="bilinear", align_corners=False)
    t = t.reshape(B, grid * grid).clamp(min=0)
    return t / t.sum(dim=-1, keepdim=True).clamp(min=1e-8)


# ─── GatedCrossAttn ──────────────────────────────────────────────────────────
class GatedCrossAttn(nn.Module):
    """Patch features (queries) attend to text features (keys/values) with tanh gate."""

    def __init__(self, d_model: int, d_kv: int, num_heads: int = 4):
        super().__init__()
        self.norm_q  = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_kv)
        self.proj_kv = nn.Linear(d_kv, d_model, bias=False)
        self.attn    = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.gate    = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        kv: torch.Tensor,
        return_attn: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # x: (B, N, d_model)  kv: (B, M, d_kv)
        # key_padding_mask: (B, M) bool, True = padding (attention しない)
        kv_proj = self.proj_kv(self.norm_kv(kv))
        q = self.norm_q(x)
        if return_attn:
            # need_weights=True disables Flash Attention; use it only when required
            out, attn_w = self.attn(
                q, kv_proj, kv_proj,
                key_padding_mask=key_padding_mask,
                need_weights=True,
                average_attn_weights=False,
            )
        else:
            out, _ = self.attn(q, kv_proj, kv_proj, key_padding_mask=key_padding_mask,
                               need_weights=False)
            attn_w = None
        result = x + self.gate.tanh() * out
        if return_attn:
            return result, attn_w  # attn_w: (B, H, N_q, N_k)
        return result


def parse_gca_blocks(spec: str, n_blocks: int) -> list[int]:
    """"all" / "odd" / "even" / "6-11" / "1,3,5" / "0,6-11" → ブロック番号のリスト。"""
    spec = spec.strip().lower()
    if spec == "all":
        return list(range(n_blocks))
    if spec == "odd":
        return list(range(1, n_blocks, 2))
    if spec == "even":
        return list(range(0, n_blocks, 2))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


# ─── _ViTBackbone (共通基底: timm ViT スタイル) ──────────────────────────────
class _ViTBackbone(nn.Module):
    """
    任意の timm ViT モデルに GatedCrossAttn を各 Transformer ブロック後に挿入する共通基底。
    num_prefix_tokens: timm が設定する値をそのまま使用 (CLS=1, register あり=1+n_reg)
    出力: (B, num_prefix + grid**2, embed_dim)
    """

    def __init__(self, model_name: str, img_size: int, pretrained: bool = True):
        super().__init__()
        import timm
        self.trunk = timm.create_model(
            model_name, pretrained=pretrained, num_classes=0, img_size=img_size
        )
        # GCA の位置: False = 各ブロックの後 (旧), True = 各ブロックの self-attn の前 (SteerViT と同じ)
        self.gca_pre = False
        d = self.trunk.embed_dim
        n = len(self.trunk.blocks)
        self.gated_cross_attn = nn.ModuleList([
            GatedCrossAttn(d, d) for _ in range(n)
        ])
        self.gca_blocks = list(range(n))   # GCA を置くブロック番号
        # 中間層の教師づけ用: ここに入れたブロックの出力 (final norm 前) を forward ごとに self.captured へ保存
        self.capture_blocks: tuple[int, ...] = ()
        self.captured: dict[int, torch.Tensor] = {}

    def set_gca_blocks(self, blocks: list[int], num_heads: int = 4) -> None:
        """GCA を指定ブロックだけに置く。state_dict のキー (gated_cross_attn.<block>.*) は全ブロック版と同じ。
        num_heads: GCA のヘッド数 (内部次元は embed_dim のまま、1 ヘッド embed_dim / num_heads 次元)。"""
        n = len(self.trunk.blocks)
        blocks = sorted(set(blocks))
        if not blocks or blocks[0] < 0 or blocks[-1] >= n:
            raise ValueError(f"gca_blocks must be within 0..{n - 1}, got {blocks}")
        d = self.trunk.embed_dim
        if d % num_heads:
            raise ValueError(f"embed_dim {d} is not divisible by gca_heads {num_heads}")
        self.gated_cross_attn = nn.ModuleDict({str(i): GatedCrossAttn(d, d, num_heads) for i in blocks})
        self.gca_blocks = blocks

    def gca_items(self, gcas: nn.Module | None = None) -> list[tuple[int, nn.Module]]:
        """(ブロック番号, GatedCrossAttn) のリスト。gcas を渡すとその GCA の組 (同じ形式) を使う。"""
        gcas = self.gated_cross_attn if gcas is None else gcas
        if isinstance(gcas, nn.ModuleDict):
            return [(int(k), m) for k, m in gcas.items()]
        return list(enumerate(gcas))

    def forward(
        self,
        x: torch.Tensor,
        text_feats: torch.Tensor,
        attn_mask=None,
        return_attn: bool = False,
        gcas: nn.Module | None = None,
    ) -> torch.Tensor | tuple:
        """gcas: 使う GCA の組 (None = self.gated_cross_attn)。visual prompt 用の別の GCA を差し込むのに使う。"""
        t = self.trunk
        x = t.patch_embed(x)
        pos_out = t._pos_embed(x)
        if isinstance(pos_out, tuple):
            x, rope = pos_out
        else:
            x, rope = pos_out, None
        if t.patch_drop is not None:
            x = t.patch_drop(x)
        x = t.norm_pre(x)

        sa_maps: list | None = [] if return_attn else None
        ca_maps: list | None = [] if return_attn else None

        def _run_block(x):
            if return_attn:
                _patch_sa_capture(block.attn)
                try:
                    x = block(x) if rope is None else block(x, rope=rope)
                finally:
                    sa_maps.append(_unpatch_sa_capture(block.attn))
                return x
            return block(x) if rope is None else block(x, rope=rope)

        def _run_ca(x):
            if return_attn:
                x, ca_w = ca(x, text_feats, return_attn=True, key_padding_mask=attn_mask)
                ca_maps.append(ca_w)
                return x
            return ca(x, text_feats, key_padding_mask=attn_mask)

        gca_of = dict(self.gca_items(gcas))
        self.captured = {}
        for bi, block in enumerate(t.blocks):
            ca = gca_of.get(bi)
            if ca is None:                      # このブロックには GCA なし
                if return_attn:
                    ca_maps.append(None)
                x = _run_block(x)
            elif self.gca_pre:
                x = _run_block(_run_ca(x))
            else:
                x = _run_ca(_run_block(x))
            if bi in self.capture_blocks:
                self.captured[bi] = x

        x = t.norm(x)
        if return_attn:
            return x, sa_maps, ca_maps
        return x


# ─── TinyViTBackbone ──────────────────────────────────────────────────────────
class TinyViTBackbone(_ViTBackbone):
    """vit_tiny_patch16_224: 12 blocks, output (B, 197, 192)"""

    def __init__(self, pretrained: bool = True):
        super().__init__(TINY_VIT_MODEL, TINY_VIT_IMG_SIZE, pretrained)


# ─── DINOv3ViTSBackbone ───────────────────────────────────────────────────────
class DINOv3ViTSBackbone(_ViTBackbone):
    """
    DINOv3 ViT-S/16 distilled (vit_small_patch16_dinov3.lvd1689m): 12 blocks, output (B, 197, 384)
    16px patch × 224px → 14×14 = 196 patch tokens + 1 CLS token
    timm >= 1.0.20 が必要。
    """

    def __init__(self, pretrained: bool = True):
        super().__init__(DINOV3_VITS_MODEL, DINOV3_VITS_IMG_SIZE, pretrained)


# ─── _StemStageBackbone (共通基底: FastViT / MobileViT スタイル) ──────────────
class _StemStageBackbone(nn.Module):
    """
    stem + stages + final_conv 構造を持つモデル用の共通バックボーン。
    (FastViT-T8, MobileViT-xxs など)

    各ステージの後に GatedCrossAttn を挿入し、最後に final_conv を適用する。
    num_prefix_tokens = 0 (CLS トークンなし)
    出力: (B, grid**2, final_dim)
    """

    def __init__(
        self,
        model_name:  str,
        embed_dims:  tuple[int, ...],
        final_dim:   int,
        pretrained:  bool = True,
    ):
        super().__init__()
        import timm
        self.trunk = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.trunk.num_prefix_tokens = 0
        self.trunk.embed_dim = final_dim
        # One GCA per stage; d_kv=final_dim (connector が final_dim 次元に射影)
        self.gated_cross_attn = nn.ModuleList([
            GatedCrossAttn(d_model=d, d_kv=final_dim)
            for d in embed_dims
        ])

    def forward(
        self,
        x: torch.Tensor,
        text_feats: torch.Tensor,
        attn_mask=None,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple:
        t = self.trunk
        x = t.stem(x)

        ca_maps: list | None = [] if return_attn else None

        for stage, ca in zip(t.stages, self.gated_cross_attn):
            x = stage(x)                              # (B, C_i, H_i, W_i)
            B, C, H, W = x.shape
            x_flat = x.flatten(2).transpose(1, 2)    # (B, H*W, C_i)
            if return_attn:
                x_flat, ca_w = ca(x_flat, text_feats, return_attn=True, key_padding_mask=attn_mask)
                ca_maps.append(ca_w)  # keep in graph: grad trains GCA directly
            else:
                x_flat = ca(x_flat, text_feats, key_padding_mask=attn_mask)
            x = x_flat.transpose(1, 2).reshape(B, C, H, W)

        x = t.final_conv(x)                          # (B, final_dim, H', W')
        x_out = x.flatten(2).transpose(1, 2)         # (B, grid**2, final_dim)

        if return_attn:
            return x_out, [], ca_maps  # SA maps なし
        return x_out


# ─── FastViTBackbone ──────────────────────────────────────────────────────────
class FastViTBackbone(_StemStageBackbone):
    """fastvit_t8: 4 stages, output (B, 64, 768)"""

    def __init__(self, pretrained: bool = True):
        super().__init__(
            model_name = FASTVIT_T8_MODEL,
            embed_dims = FASTVIT_T8_EMBED_DIMS,
            final_dim  = FASTVIT_T8_DIM,
            pretrained = pretrained,
        )


# ─── EfficientFormerV2Backbone ───────────────────────────────────────────────
class EfficientFormerV2Backbone(nn.Module):
    """efficientformerv2_s0: GCA inserted after every EfficientFormerV2Block.

    Block layout (S0):
      stage[0]: 2 blocks  (MLP-only)          56×56  dim=32
      stage[1]: 2 blocks  (MLP-only)          28×28  dim=48
      stage[2]: 6 blocks  (4 MLP + 2 Attn)   14×14  dim=96
      stage[3]: 4 blocks  (2 MLP + 2 Attn)    7×7   dim=176
    Total: 14 GCA modules.  Output: (B, 49, 176).
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        import timm
        self.trunk = timm.create_model(
            EFFICIENTFORMERV2_S0_MODEL, pretrained=pretrained, num_classes=0
        )
        self.trunk.num_prefix_tokens = 0
        self.trunk.embed_dim = EFFICIENTFORMERV2_S0_DIM

        # One GCA per block; d_model = stage dim, d_kv = final_dim (connector output)
        gca_list = []
        for stage, d in zip(self.trunk.stages, EFFICIENTFORMERV2_S0_EMBED_DIMS):
            for _ in stage.blocks:
                gca_list.append(GatedCrossAttn(d_model=d, d_kv=EFFICIENTFORMERV2_S0_DIM))
        self.gated_cross_attn = nn.ModuleList(gca_list)

    def forward(
        self,
        x: torch.Tensor,
        text_feats: torch.Tensor,
        attn_mask=None,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple:
        t = self.trunk
        x = t.stem(x)

        ca_maps: list | None = [] if return_attn else None
        gca_iter = iter(self.gated_cross_attn)

        for stage in t.stages:
            x = stage.downsample(x)
            for block in stage.blocks:
                x = block(x)                         # (B, C_i, H_i, W_i)
                B, C, H, W = x.shape
                x_flat = x.flatten(2).transpose(1, 2)    # (B, H*W, C_i)
                ca = next(gca_iter)
                if return_attn:
                    x_flat, ca_w = ca(x_flat, text_feats, return_attn=True, key_padding_mask=attn_mask)
                    ca_maps.append(ca_w)
                else:
                    x_flat = ca(x_flat, text_feats, key_padding_mask=attn_mask)
                x = x_flat.transpose(1, 2).reshape(B, C, H, W)

        x = t.norm(x)                                # BatchNorm2d (no dim change)
        x_out = x.flatten(2).transpose(1, 2)         # (B, 49, 176)

        if return_attn:
            return x_out, [], ca_maps
        return x_out


# ─── MobileViTXXSBackbone ─────────────────────────────────────────────────────
class MobileViTXXSBackbone(_StemStageBackbone):
    """mobilevit_xxs: 5 stages, output (B, 64, 320)"""

    def __init__(self, pretrained: bool = True):
        super().__init__(
            model_name = MOBILEVIT_XXS_MODEL,
            embed_dims = MOBILEVIT_XXS_EMBED_DIMS,
            final_dim  = MOBILEVIT_XXS_DIM,
            pretrained = pretrained,
        )


# ─── TinySteerViT ─────────────────────────────────────────────────────────────
class TinySteerViT(nn.Module):
    """
    SteerViT-compatible model with pluggable vision backbone.

    学習対象: connector, gated_cross_attn, lin_seg_head。
    凍結:     vision_model.trunk, text_model

    vision_encoder: VISION_ENCODERS のキー ("vit_tiny" | "fastvit_t8")
    text_encoder:   TEXT_ENCODERS のキー (例: "distilroberta", "tinybert-l4", …)

    SteerViT と同一インターフェース:
      .vision_model.trunk.num_prefix_tokens : 1 (vit_tiny) / 0 (fastvit_t8)
      .num_img_tokens                       : 196 (vit_tiny) / 64 (fastvit_t8)
      .lin_seg_head                         : Linear(d_vis, 1)
    """

    def __init__(
        self,
        pretrained_backbone: bool = True,
        text_encoder: str = "distilroberta",
        vision_encoder: str = "vit_tiny",
        gca_mask: bool = False,
        gca_pos: str = "post",
        gca_blocks: str | None = None,
        gca_heads: int | None = None,
        connector: str = "linear",
    ):
        """
        gca_mask: True で GCA が text の padding トークンを見ないようにする (key_padding_mask)。
                  False (旧) だとバッチ内の padding 数で出力が変わる。
        gca_pos : "post" = 各ブロックの後 (旧) / "pre" = 各ブロックの self-attn の前 (SteerViT と同じ)。
                  ViT 系 (vit_tiny / dinov3_vits) のみ。他は常にステージ/ブロックの後。
        gca_blocks: GCA を置くブロック (ViT 系のみ)。None / "all" = 全ブロック、"odd" / "even"、
                  "6-11" のような範囲、"1,3,5" のようなリスト (組み合わせ可: "0,6-11")。
        gca_heads: GCA のヘッド数 (ViT 系のみ)。None = 4。内部次元は embed_dim のままで、パラメータ数は変わらない。
        connector: テキスト特徴を GCA に渡す前の変換。"linear" (旧) / "mlp" (Linear → GELU → Linear、隠れ層 4 × d_vis)。
        旧チェックポイントとの互換のためデフォルトは旧挙動。学習時は train.py のデフォルト (mask あり / pre) を使う。
        """
        super().__init__()
        if gca_pos not in ("post", "pre"):
            raise ValueError(f"gca_pos must be 'post' or 'pre', got {gca_pos!r}")
        if text_encoder not in TEXT_ENCODERS:
            raise ValueError(
                f"Unknown text_encoder {text_encoder!r}. "
                f"Choose from {list(TEXT_ENCODERS)}"
            )
        if vision_encoder not in VISION_ENCODERS:
            raise ValueError(
                f"Unknown vision_encoder {vision_encoder!r}. "
                f"Choose from {list(VISION_ENCODERS)}"
            )
        enc_cfg = TEXT_ENCODERS[text_encoder]
        d_text  = enc_cfg["d_text"]
        hf_id   = enc_cfg["hf_id"]
        vis_cfg = VISION_ENCODERS[vision_encoder]

        self.text_encoder_name   = text_encoder
        self.vision_encoder_name = vision_encoder
        self.img_size            = vis_cfg["img_size"]
        self.grid_size           = vis_cfg["grid"]

        _backbone_cls = {
            "vit_tiny":              TinyViTBackbone,
            "fastvit_t8":            FastViTBackbone,
            "efficientformerv2_s0":  EfficientFormerV2Backbone,
            "mobilevit_xxs":         MobileViTXXSBackbone,
            "dinov3_vits":           DINOv3ViTSBackbone,
        }
        self.vision_model = _backbone_cls[vision_encoder](pretrained=pretrained_backbone)
        self.gca_mask = gca_mask
        self.gca_pos  = gca_pos
        if gca_pos == "pre":
            if not isinstance(self.vision_model, _ViTBackbone):
                raise ValueError(f"gca_pos='pre' は ViT 系のみ対応 (vision_encoder={vision_encoder})")
            self.vision_model.gca_pre = True
        self.gca_blocks = gca_blocks
        self.gca_heads  = gca_heads
        if gca_blocks not in (None, "all") or gca_heads not in (None, 4):
            if not isinstance(self.vision_model, _ViTBackbone):
                raise ValueError(f"gca_blocks / gca_heads は ViT 系のみ対応 (vision_encoder={vision_encoder})")
            n_blk = len(self.vision_model.trunk.blocks)
            self.vision_model.set_gca_blocks(parse_gca_blocks(gca_blocks or "all", n_blk),
                                             num_heads=gca_heads or 4)

        d_vis                  = self.vision_model.trunk.embed_dim
        self.connector_type    = connector
        if connector == "linear":
            self.connector = nn.Linear(d_text, d_vis)
        elif connector == "mlp":
            # SteerViT と同じくトークンごとの 2 層 MLP (隠れ層 4 × d_vis)
            self.connector = nn.Sequential(
                nn.Linear(d_text, 4 * d_vis), nn.GELU(), nn.Linear(4 * d_vis, d_vis),
            )
        else:
            raise ValueError(f"connector must be 'linear' or 'mlp', got {connector!r}")
        self.lin_seg_head      = nn.Linear(d_vis, 1)
        self.num_img_tokens    = vis_cfg["grid"] ** 2

        from transformers import AutoTokenizer, AutoModel
        self.tokenizer  = AutoTokenizer.from_pretrained(hf_id)
        self.text_model = AutoModel.from_pretrained(hf_id)
        for p in self.text_model.parameters():
            p.requires_grad_(False)

    def forward(
        self,
        images: torch.Tensor,
        texts: list[str],
        return_attn: bool = False,
    ) -> torch.Tensor | tuple:
        """Full forward → (B, N+prefix, d_vis), or tuple with attn maps when return_attn=True."""
        device = images.device
        tok = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=128, return_tensors="pt",
        )
        tok = {k: v.to(device) for k, v in tok.items()}
        with torch.no_grad():
            text_out = self.text_model(**tok)
        text_seq   = text_out.last_hidden_state          # (B, L, d_text)
        text_feats = self.connector(text_seq)             # (B, L, d_vis)
        self._last_text_mask = tok["attention_mask"].bool()   # (B, L) 有効 token (attn 蒸留用)
        pad_mask   = (tok["attention_mask"] == 0) if self.gca_mask else None
        return self.vision_model(images, text_feats, attn_mask=pad_mask, return_attn=return_attn)


# ─── Visual prompt (SAVPE) ────────────────────────────────────────────────────
class _ConvBNAct(nn.Sequential):
    """Conv2d (bias なし) → BatchNorm → SiLU (ultralytics の Conv と同じ)。"""

    def __init__(self, c1: int, c2: int, k: int = 1):
        super().__init__(nn.Conv2d(c1, c2, k, padding=k // 2, bias=False), nn.BatchNorm2d(c2), nn.SiLU())


class SAVPE(nn.Module):
    """
    Spatial-Aware Visual Prompt Embedding (YOLOE, Wang et al. 2025) の構造をそのまま移したもの。重みはフルスクラッチ。
    YOLOE では解像度の違う 3 段の特徴を受けて小さい段を upsample するが、ここでは DINOv3 の 3 ブロックの出力
    (全て 14×14) を使うので upsample はない。

      意味の枝   cv1 → cv3 : 特徴 → embed 次元 (c グループに分ける)
      活性の枝   cv2 → cv4 → (+ プロンプトマスク cv5) → cv6 : グループごとの空間の重み (マスク内で softmax)
      出力       グループごとにマスク内の意味特徴を重み付き和 → 連結 → L2 正規化   (B, Q, embed)
    """

    def __init__(self, ch: list[int], c3: int, embed: int, c: int = 16):
        super().__init__()
        if embed % c:
            raise ValueError(f"embed {embed} は c {c} で割り切れる必要がある")
        n = len(ch)
        self.cv1 = nn.ModuleList(nn.Sequential(_ConvBNAct(x, c3, 3), _ConvBNAct(c3, c3, 3)) for x in ch)
        self.cv2 = nn.ModuleList(_ConvBNAct(x, c3, 1) for x in ch)
        self.c = c
        self.cv3 = nn.Conv2d(n * c3, embed, 1)
        self.cv4 = nn.Conv2d(n * c3, c, 3, padding=1)
        self.cv5 = nn.Conv2d(1, c, 3, padding=1)
        self.cv6 = nn.Sequential(_ConvBNAct(2 * c, c, 3), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x: list[torch.Tensor], vp: torch.Tensor) -> torch.Tensor:
        """x: [(B, ch_i, H, W)]、vp: (B, Q, H, W) の 0/1 マスク → (B, Q, embed)。"""
        y = self.cv4(torch.cat([m(xi) for m, xi in zip(self.cv2, x)], dim=1))
        x = self.cv3(torch.cat([m(xi) for m, xi in zip(self.cv1, x)], dim=1))
        B, C, H, W = x.shape
        Q = vp.shape[1]
        x = x.view(B, C, -1)
        y = y.reshape(B, 1, self.c, H, W).expand(-1, Q, -1, -1, -1).reshape(B * Q, self.c, H, W)
        vp = vp.to(y.dtype).reshape(B * Q, 1, H, W)
        y = self.cv6(torch.cat((y, self.cv5(vp)), dim=1))
        y = y.reshape(B, Q, self.c, -1).float()
        vp = vp.reshape(B, Q, 1, -1)
        score = y.masked_fill(vp == 0, torch.finfo(y.dtype).min).softmax(dim=-1).to(x.dtype)
        agg = score.transpose(-2, -3) @ x.reshape(B, self.c, C // self.c, -1).transpose(-1, -2)
        return F.normalize(agg.transpose(-2, -3).reshape(B, Q, -1).float(), dim=-1, p=2)


def box_to_patch_mask(boxes: torch.Tensor, grid: int, min_frac: float = 0.25) -> torch.Tensor:
    """相対 xyxy の bbox (B, 4) → プロンプトマスク (B, grid, grid)。
    bbox が min_frac 以上を覆うパッチと、bbox の中心を含むパッチを 1 にする (小さい物体でも最低 1 パッチ)。"""
    t = torch.arange(grid, device=boxes.device, dtype=boxes.dtype)
    p1, p2 = t / grid, (t + 1) / grid
    x1, y1, x2, y2 = (boxes[:, i].view(-1, 1) for i in range(4))
    ox = (torch.minimum(x2, p2) - torch.maximum(x1, p1)).clamp(min=0) * grid
    oy = (torch.minimum(y2, p2) - torch.maximum(y1, p1)).clamp(min=0) * grid
    m = (oy[:, :, None] * ox[:, None, :]) >= min_frac
    cx = ((x1 + x2) / 2 * grid).long().clamp(0, grid - 1).view(-1)
    cy = ((y1 + y2) / 2 * grid).long().clamp(0, grid - 1).view(-1)
    m[torch.arange(len(boxes), device=boxes.device), cy, cx] = True
    return m


class VisualPromptPilot(nn.Module):
    """
    visual prompt 版 MiniPilot: 参照画像の bbox で示した物体と同じカテゴリの物体を、別画像のヒートマップで示す。

    参照画像は凍結した DINOv3 (本体と同じ trunk、GCA なし) に通す。プロンプトのエンコーダは 2 種類:
      encoder="region" (既定): bbox 内のパッチ特徴 (最終層、final norm 後) をそのまま GCA の key/value にする
                     (可変長、bbox 外は key_padding_mask)。テキストの「単語トークン列 → connector → GCA」と同じ形。
                     vp_connector はトークンごとの 2 層 MLP (テキストの MLP connector と同じ形)。
      encoder="savpe": ref_blocks の出力 + bbox マスク → SAVPE (YOLOE と同じ構造、フルスクラッチ) → d_vpe 次元の
                     1 ベクトル → vp_connector (2 層 MLP) で n_tokens 個のトークンにする。

    共通で学習するもの (base は全体を凍結):
      vp_null      : n_null 個の学習するトークン。プロンプトのトークンと一緒に key/value に入れる
                     (テキストの [CLS]/[SEP] のような「プロンプトに似ていないパッチ」の行き先)。
      vp_gca       : テキスト用とは別の GCA (同じブロック・ヘッド数)。base の GCA の重みで初期化する。
      vp_seg_head  : base の lin_seg_head で初期化した別のヘッド。
    """

    def __init__(self, base: "TinySteerViT", encoder: str = "region", d_vpe: int = 512, n_tokens: int = 4,
                 n_null: int = 4, ref_blocks: tuple[int, ...] = (3, 7, 11), savpe_c3: int = 256,
                 init_from_base: bool = True):
        import copy
        super().__init__()
        if encoder not in ("region", "savpe"):
            raise ValueError(f"encoder must be 'region' or 'savpe', got {encoder!r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        vm = base.vision_model
        d = vm.trunk.embed_dim
        self.encoder = encoder
        self.d_vis, self.n_tokens, self.n_null, self.d_vpe = d, n_tokens, n_null, d_vpe
        self.ref_blocks = tuple(ref_blocks)
        self.grid = base.grid_size
        if encoder == "savpe":
            self.savpe = SAVPE([d] * len(self.ref_blocks), savpe_c3, d_vpe)
            self.vp_connector = nn.Sequential(nn.Linear(d_vpe, 4 * d), nn.GELU(), nn.Linear(4 * d, n_tokens * d))
        else:
            self.vp_connector = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.vp_null = nn.Parameter(torch.randn(n_null, d) * 0.02)
        self.vp_gca = copy.deepcopy(vm.gated_cross_attn)
        self.vp_seg_head = copy.deepcopy(base.lin_seg_head)
        if not init_from_base:
            for m in self.vp_gca.modules():
                if isinstance(m, GatedCrossAttn):
                    m.gate.data.zero_()
        for p in list(self.vp_gca.parameters()) + list(self.vp_seg_head.parameters()):
            p.requires_grad_(True)

    @torch.no_grad()
    def ref_features(self, ref_images: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """参照画像 → (最終層のパッチ特徴 (B, grid*grid, d), ref_blocks の出力 [(B, d, grid, grid)])。
        凍結した DINOv3 を GCA なしで通す。"""
        vm = self.base.vision_model
        saved = vm.capture_blocks
        vm.capture_blocks = self.ref_blocks if self.encoder == "savpe" else ()
        try:
            out = vm(ref_images, None, gcas=nn.ModuleDict())
            caps = [vm.captured[b] for b in vm.capture_blocks]
        finally:
            vm.capture_blocks = saved
            vm.captured = {}
        npt, B, g = vm.trunk.num_prefix_tokens, ref_images.shape[0], self.ref_grid(ref_images)
        return out[:, npt:], [c[:, npt:].transpose(1, 2).reshape(B, self.d_vis, g, g) for c in caps]

    def ref_grid(self, ref_images: torch.Tensor) -> int:
        """参照画像のパッチグリッド (参照は対象と違う解像度でもよい。例: 112px の切り出し → 7)。"""
        return ref_images.shape[-1] // self.base.vision_model.trunk.patch_embed.patch_size[0]

    def encode_prompt(self, ref_images: torch.Tensor, ref_boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """参照画像 (B, 3, S, S) + 相対 xyxy bbox (B, 4) → GCA の (key/value (B, M, d), key_padding_mask (B, M))。
        key_padding_mask は True = 使わない (bbox 外のパッチ)。null トークンは常に使う。"""
        B = ref_images.shape[0]
        vp = box_to_patch_mask(ref_boxes.float(), self.ref_grid(ref_images))  # (B, g, g) bool
        last, blocks = self.ref_features(ref_images)
        if self.encoder == "savpe":
            vpe = self.savpe(blocks, vp.unsqueeze(1))[:, 0]                   # (B, d_vpe)
            tok = self.vp_connector(vpe).view(B, self.n_tokens, self.d_vis)
            pad = torch.zeros(B, self.n_tokens, dtype=torch.bool, device=tok.device)
        else:
            tok = self.vp_connector(last)                                     # (B, g*g, d)
            pad = ~vp.view(B, -1)
        null = self.vp_null.unsqueeze(0).expand(B, -1, -1).to(tok.dtype)
        pad_null = torch.zeros(B, self.n_null, dtype=torch.bool, device=tok.device)
        return torch.cat([tok, null], dim=1), torch.cat([pad, pad_null], dim=1)

    def forward(self, images: torch.Tensor, ref_images: torch.Tensor | None = None,
                ref_boxes: torch.Tensor | None = None, prompt: tuple | None = None) -> torch.Tensor:
        """→ パッチの logits (B, grid*grid)。prompt (encode_prompt の戻り値) を渡すと参照のエンコードを省く。"""
        kv, pad = self.encode_prompt(ref_images, ref_boxes) if prompt is None else prompt
        vm = self.base.vision_model
        feats = vm(images, kv, attn_mask=pad, gcas=self.vp_gca)
        return self.vp_seg_head(feats[:, vm.trunk.num_prefix_tokens:, :]).squeeze(-1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()          # 凍結部分は常に eval
        return self

    def trainable_state_dict(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("base.")}


class AudioPromptPilot(nn.Module):
    """
    audio prompt 版 MiniPilot: 音声クリップで示したカテゴリの物体を、画像のヒートマップで示す。

    音声は凍結した音声エンコーダ (EfficientAT mn10_as) の最終層を周波数方向に平均したトークン列
    (B, T, d_audio) として事前に計算しておく (tools/precompute_audio.py)。あとは VisualPromptPilot の
    region encoder と同じ形: トークン列 → ap_connector (LayerNorm + 2 層 MLP) → 音声用の GCA。

    学習するもの (base は全体を凍結):
      ap_connector : d_audio → d のトークンごとの MLP
      ap_null      : n_null 個の学習するトークン (プロンプトに似ていないパッチの行き先)
      ap_gca       : テキスト用とは別の GCA (同じブロック・ヘッド数)。base の GCA の重みで初期化する
      ap_seg_head  : base の lin_seg_head で初期化した別のヘッド
    """

    def __init__(self, base: "TinySteerViT", d_audio: int = 960, n_null: int = 4):
        import copy
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        vm = base.vision_model
        d = vm.trunk.embed_dim
        self.d_vis, self.d_audio, self.n_null = d, d_audio, n_null
        self.ap_connector = nn.Sequential(nn.LayerNorm(d_audio), nn.Linear(d_audio, 4 * d), nn.GELU(),
                                          nn.Linear(4 * d, d))
        self.ap_null = nn.Parameter(torch.randn(n_null, d) * 0.02)
        self.ap_gca = copy.deepcopy(vm.gated_cross_attn)
        self.ap_seg_head = copy.deepcopy(base.lin_seg_head)
        for p in list(self.ap_gca.parameters()) + list(self.ap_seg_head.parameters()):
            p.requires_grad_(True)

    def encode_prompt(self, tok: torch.Tensor, tok_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """音声トークン (B, T, d_audio) + 長さ (B,) → GCA の (key/value (B, T + n_null, d), key_padding_mask)。
        key_padding_mask は True = 使わない (長さより後ろのトークン)。null トークンは常に使う。"""
        B, T = tok.shape[:2]
        kv = self.ap_connector(tok.float())
        pad = torch.arange(T, device=tok.device)[None, :] >= tok_len[:, None]
        null = self.ap_null.unsqueeze(0).expand(B, -1, -1).to(kv.dtype)
        pad_null = torch.zeros(B, self.n_null, dtype=torch.bool, device=tok.device)
        return torch.cat([kv, null], dim=1), torch.cat([pad, pad_null], dim=1)

    def forward(self, images: torch.Tensor, tok: torch.Tensor, tok_len: torch.Tensor) -> torch.Tensor:
        """→ パッチの logits (B, grid*grid)。"""
        kv, pad = self.encode_prompt(tok, tok_len)
        vm = self.base.vision_model
        feats = vm(images, kv, attn_mask=pad, gcas=self.ap_gca)
        return self.ap_seg_head(feats[:, vm.trunk.num_prefix_tokens:, :]).squeeze(-1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()          # 凍結部分は常に eval
        return self

    def trainable_state_dict(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("base.")}


class _ModalSwitch(nn.Module):
    """BertLayer の FFN 部分 (intermediate / output) をモダリティで切り替える (OmniDeBERTa §3.4 の固定ルーティング)。
    text = 元のモジュール (凍結、そのまま)、image / audio = その複製 (学習する)。state.mode で選ぶ。"""

    def __init__(self, text: nn.Module, state, modalities: tuple[str, ...]):
        import copy
        super().__init__()
        self.text = text
        self.experts = nn.ModuleDict({m: copy.deepcopy(text) for m in modalities})
        for p in self.experts.parameters():
            p.requires_grad_(True)
        self._state = [state]          # リストに入れて submodule 扱いを避ける

    def forward(self, *args, **kwargs):
        mode = self._state[0].mode
        return (self.text if mode == "text" else self.experts[mode])(*args, **kwargs)


class _LoRA(nn.Module):
    """低ランクの差分 x → B(A(x)) · alpha / r。B は 0 で初期化 (最初は元の Linear と同じ出力)。"""

    def __init__(self, d_in: int, d_out: int, r: int, alpha: float):
        super().__init__()
        self.A = nn.Linear(d_in, r, bias=False)
        self.B = nn.Linear(r, d_out, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r

    def forward(self, x):
        return self.B(self.A(x)) * self.scale


class _ModalLoRA(nn.Module):
    """attention の Linear (凍結、テキストと共有) に、選んだモダリティのときだけ LoRA の差分を足す。
    パラメータ名に ".experts." を入れて、FFN の複製と同じく trainable_state_dict に入れる。"""

    def __init__(self, text: nn.Linear, state, modalities: tuple[str, ...], r: int, alpha: float):
        super().__init__()
        self.text = text
        self.experts = nn.ModuleDict({m: _LoRA(text.in_features, text.out_features, r, alpha) for m in modalities})
        self._state = [state]

    def forward(self, x):
        y = self.text(x)
        mode = self._state[0].mode
        return y + self.experts[mode](x).to(y.dtype) if mode in self.experts else y


class OmniPromptPilot(nn.Module):
    """
    MiniLM を画像パッチと音声の入力にも使う MiniPilot (OmniDeBERTa, arXiv 2612.11176 を参考)。

    プロンプトは 1 つのモダリティだけ (画像 or 音声)。どちらも MiniLM (BertModel) の inputs_embeds に入れ、出力の
    トークン列を MiniPilot のテキスト用の connector → GCA → lin_seg_head (すべて凍結) にそのまま通す。
      画像: 参照の切り出し (ref_size px) → 16×16 の生パッチ → img_patch (Conv2d、DINOv3 の patch_embed で初期化)
            → LayerNorm、+ 行 / 列の位置埋め込み + bbox 内のパッチに img_box。[CLS] [IMG] p… [/IMG] [SEP]
      音声: 128 bin の log-mel (16 kHz、hop 10 ms、tools/precompute_mel.py) → Conv2d 3×3 stride 2 を 2 段 → Linear
            → LayerNorm (40 ms で 1 トークン)。[CLS] [AUD] f… [/AUD] [SEP]
      全トークンにモダリティ埋め込みを足す。位置は BERT の 1 次元の位置 (自動) をそのまま使う。
    MiniLM: 注意層は凍結して共用。FFN (intermediate + output (LayerNorm を含む)) をモダリティごとに複製して学習する
            (_ModalSwitch)。テキストは元の FFN を通るので、テキストの経路は変わらない。
    学習するもの: 画像 / 音声の stem、位置埋め込み、[IMG] [/IMG] [AUD] [/AUD]、モダリティ埋め込み、FFN の複製。
    """

    MODALITIES = ("image", "audio")

    def __init__(self, base: "TinySteerViT", ref_size: int = 224, n_mels: int = 128, audio_ch: int = 64,
                 mel_mean: float = 0.0, mel_std: float = 1.0, emb_scale: float = 0.05, d_audio_teacher: int = 0,
                 img_stem: str = "patch", lora_rank: int = 0, lora_modalities: tuple[str, ...] = ("image",),
                 img_gca: bool = False, aud_gca: bool = False):
        super().__init__()
        assert img_stem in ("patch", "conv"), img_stem
        self.img_stem = img_stem
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        tm = base.text_model
        d = tm.config.hidden_size
        self.d, self.ref_size, self.n_mels = d, ref_size, n_mels
        # conv の入口は ref_size に関わらず 7×7 のトークンにする (112 → 16 倍 = 4 段、224 → 32 倍 = 5 段)
        self.patch = 16 if img_stem == "patch" else max(16, ref_size // 7)
        self.grid = ref_size // self.patch
        self.mel_mean, self.mel_std = mel_mean, mel_std

        # 画像の stem: DINOv3 の patch_embed (ViT-S/16、384 次元) で初期化 → LayerNorm で単語埋め込みの大きさに揃える
        #   img_stem="conv": 生パッチの線形 1 層の代わりに、3×3 stride 2 の畳み込み 4 段 (16 倍に縮小) + 1×1
        #   (Xiao et al. 2021 "Early Convolutions Help Transformers See Better" の畳み込みの入口)。こちらは乱数で初期化
        pe = base.vision_model.trunk.patch_embed.proj
        if img_stem == "conv":
            n_down = self.patch.bit_length() - 1                     # 16 → 4 段、32 → 5 段
            assert 2 ** n_down == self.patch, self.patch
            ch, layers, c_in = (48, 96, 192, 384, 384, 384)[:n_down], [], 3
            for c in ch:
                layers += [nn.Conv2d(c_in, c, 3, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
                c_in = c
            self.img_patch = nn.Sequential(*layers, nn.Conv2d(c_in, d, 1))
        else:
            self.img_patch = nn.Conv2d(3, d, self.patch, self.patch)
            if pe.weight.shape == self.img_patch.weight.shape:
                self.img_patch.load_state_dict(pe.state_dict())
        self.img_norm = nn.LayerNorm(d)
        self.img_row = nn.Parameter(torch.randn(self.grid, d) * 0.02)
        self.img_col = nn.Parameter(torch.randn(self.grid, d) * 0.02)
        self.img_box = nn.Parameter(torch.randn(d) * 0.02)
        # 音声の stem (OmniDeBERTa §3.2): 3×3 stride 2 を 2 段 → 周波数方向をまとめて Linear
        self.aud_conv = nn.Sequential(nn.Conv2d(1, audio_ch, 3, 2, 1), nn.GELU(),
                                      nn.Conv2d(audio_ch, audio_ch, 3, 2, 1), nn.GELU())
        self.aud_proj = nn.Linear(audio_ch * ((n_mels + 3) // 4), d)
        self.aud_norm = nn.LayerNorm(d)
        for ln in (self.img_norm, self.aud_norm):
            nn.init.constant_(ln.weight, emb_scale)       # 単語埋め込みの標準偏差 (~0.056) 程度にする
        # 区切りトークンとモダリティ埋め込み。区切りは [SEP] の単語埋め込みで初期化
        we = tm.embeddings.word_embeddings.weight
        sep = we[base.tokenizer.sep_token_id].detach().clone().cpu()
        self.markers = nn.Parameter(sep[None].repeat(4, 1) + torch.randn(4, d) * 0.01)  # [IMG] [/IMG] [AUD] [/AUD]
        self.modality = nn.Parameter(torch.zeros(len(self.MODALITIES), d))
        self.register_buffer("cls_sep", torch.stack([we[base.tokenizer.cls_token_id], we[base.tokenizer.sep_token_id]]
                                                    ).detach().clone(), persistent=False)
        # FFN の複製 (モダリティごと)
        self._mode = type("Mode", (), {"mode": "text"})()
        for layer in tm.encoder.layer:
            layer.intermediate = _ModalSwitch(layer.intermediate, self._mode, self.MODALITIES)
            layer.output = _ModalSwitch(layer.output, self._mode, self.MODALITIES)
            # attention の LoRA (lora_rank > 0): q / k / v / 出力の Linear に、lora_modalities のときだけ差分を足す
            if lora_rank > 0:
                att = layer.attention
                for obj, name in ((att.self, "query"), (att.self, "key"), (att.self, "value"), (att.output, "dense")):
                    setattr(obj, name, _ModalLoRA(getattr(obj, name), self._mode, tuple(lora_modalities),
                                                  lora_rank, 2.0 * lora_rank))
        # モダリティ用の GCA (img_gca / aud_gca=True): テキスト用の GCA を複製して学習する (connector とヘッドは共有のまま)
        import copy
        self.img_gca = self.aud_gca = None
        for flag, attr in ((img_gca, "img_gca"), (aud_gca, "aud_gca")):
            if flag:
                setattr(self, attr, copy.deepcopy(base.vision_model.gated_cross_attn))
                for p in getattr(self, attr).parameters():
                    p.requires_grad_(True)
        self._teacher_cache: dict[str, torch.Tensor] = {}
        # 蒸留用のヘッド (学習時だけ使う、OmniDeBERTa §4.1 の教師特徴の予測に相当)
        #   img_distill: MiniLM の画像トークンの出力 → 凍結 DINOv3 の参照のパッチ特徴
        #   aud_distill: MiniLM の音声トークン (8 個 = 320 ms ごとの平均) → mn10 のトークン (d_audio_teacher 次元)
        d_vis = base.vision_model.trunk.embed_dim
        self.img_distill = nn.Linear(d, d_vis)
        self.aud_distill = nn.Linear(d, d_audio_teacher) if d_audio_teacher else None

    # ── プロンプトのトークン列 ────────────────────────────────────────────────────
    def _wrap(self, x: torch.Tensor, valid: torch.Tensor, m: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, T, d) + 有効 (B, T) → [CLS] [M] x [/M] [SEP] (B, T + 4, d)、attention_mask (B, T + 4)。
        有効でないトークン (音声の長さより後ろ) は mask だけで落とす ([/M] [SEP] は末尾に置く)。"""
        B = x.shape[0]
        cls, sep = (t.to(x.dtype).expand(B, 1, -1) for t in self.cls_sep[:, None, :])
        o, c = (self.markers[2 * m + k].to(x.dtype).expand(B, 1, -1) for k in (0, 1))
        seq = torch.cat([cls, o, x, c, sep], 1) + self.modality[m].to(x.dtype)
        one = torch.ones(B, 2, dtype=torch.long, device=x.device)
        return seq, torch.cat([one, valid.long(), one], 1)

    def embed_image(self, ref: torch.Tensor, box: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """参照 (B, 3, S, S) + 切り出し内の相対 xyxy bbox (B, 4) → inputs_embeds, attention_mask。"""
        x = self.img_patch(ref)                                    # (B, d, g, g)
        B, _, g, _ = x.shape
        x = self.img_norm(x.flatten(2).transpose(1, 2))            # (B, g*g, d)
        pos = (self.img_row[:g, None, :] + self.img_col[None, :g, :]).reshape(g * g, -1)
        inb = box_to_patch_mask(box.float(), g).view(B, -1, 1)
        x = x + pos.to(x.dtype) + inb.to(x.dtype) * self.img_box.to(x.dtype)
        return self._wrap(x, torch.ones(B, g * g, dtype=torch.bool, device=x.device), 0)

    def embed_audio(self, mel: torch.Tensor, mel_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """log-mel (B, T, n_mels) + フレーム数 (B,) → inputs_embeds, attention_mask (40 ms で 1 トークン)。"""
        x = (mel.float() - self.mel_mean) / self.mel_std
        x = self.aud_conv(x.unsqueeze(1))                          # (B, C, T/4, F/4)
        x = self.aud_proj(x.permute(0, 2, 1, 3).flatten(2))        # (B, T/4, d)
        x = self.aud_norm(x)
        n = (mel_len + 3) // 4
        valid = torch.arange(x.shape[1], device=x.device)[None, :] < n[:, None]
        return self._wrap(x * valid.unsqueeze(-1).to(x.dtype), valid, 1)

    def encode(self, emb: torch.Tensor, mask: torch.Tensor, modality: str) -> torch.Tensor:
        """inputs_embeds → MiniLM の最終層 (B, L, d)。FFN はそのモダリティの複製を使う。"""
        self._mode.mode = modality
        try:
            return self.base.text_model(inputs_embeds=emb, attention_mask=mask,
                                        token_type_ids=torch.zeros_like(mask)).last_hidden_state
        finally:
            self._mode.mode = "text"

    # ── ヒートマップ ──────────────────────────────────────────────────────────────
    def heat(self, images: torch.Tensor, h: torch.Tensor, mask: torch.Tensor,
             gcas: nn.Module | None = None) -> torch.Tensor:
        """MiniLM の出力 → テキスト用の connector → GCA → lin_seg_head (凍結) → パッチの logits (B, grid²)。
        gcas: 使う GCA の組 (None = テキスト用の凍結した GCA)。"""
        b = self.base
        kv = b.connector(h)
        pad = (mask == 0) if b.gca_mask else None
        feats = b.vision_model(images, kv, attn_mask=pad, gcas=gcas)
        return b.lin_seg_head(feats[:, b.vision_model.trunk.num_prefix_tokens:]).squeeze(-1)

    @staticmethod
    def pool(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """sentence-transformers と同じ平均プーリング → L2 正規化。"""
        m = mask.unsqueeze(-1).to(h.dtype)
        return F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)

    def forward_image(self, images, ref, box, return_emb: bool = False):
        """return_emb=True → (logits, 文埋め込み, MiniLM の出力 (B, L, d), attention_mask)。"""
        emb, mask = self.embed_image(ref, box)
        h = self.encode(emb, mask, "image")
        z = self.heat(images, h, mask, gcas=self.img_gca)
        return (z, self.pool(h, mask), h, mask) if return_emb else z

    def forward_audio(self, images, mel, mel_len, return_emb: bool = False):
        emb, mask = self.embed_audio(mel, mel_len)
        h = self.encode(emb, mask, "audio")
        z = self.heat(images, h, mask, gcas=self.aud_gca)
        return (z, self.pool(h, mask), h, mask) if return_emb else z

    def distill_image_loss(self, h: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """MiniLM の画像トークン → img_distill と、凍結 DINOv3 の参照のパッチ特徴 (最終層) の 1 − cos の平均。"""
        vm = self.base.vision_model
        with torch.no_grad():
            tgt = vm(ref, None, gcas=nn.ModuleDict())[:, vm.trunk.num_prefix_tokens:].float()
        n, g = tgt.shape[1], self.grid
        if n != g * g:                                             # 教師のパッチが細かい (224 → 14×14) ときは平均して 7×7 に
            tg = int(round(n ** 0.5))
            tgt = F.adaptive_avg_pool2d(tgt.transpose(1, 2).reshape(tgt.shape[0], -1, tg, tg), g)
            tgt = tgt.flatten(2).transpose(1, 2)
            n = g * g
        pred = self.img_distill(h[:, 2:2 + n]).float()
        return (1 - F.cosine_similarity(pred, tgt, dim=-1)).mean()

    def distill_audio_loss(self, h: torch.Tensor, mask: torch.Tensor, tok: torch.Tensor,
                           tok_len: torch.Tensor) -> torch.Tensor:
        """MiniLM の音声トークン (40 ms ごと) を 8 個ずつ平均 (= mn10 の 1 トークン、320 ms) → aud_distill と、
        mn10 のトークン tok (B, K, d_audio_teacher) の 1 − cos。tok_len より後ろの教師は使わない。"""
        valid = mask[:, 2:-2].to(h.dtype)                         # 音声トークンの有効 (B, T')
        x = h[:, 2:-2] * valid.unsqueeze(-1)
        T, K = x.shape[1], tok.shape[1]
        seg = torch.arange(T, device=h.device) // 8                 # 学習トークン → mn10 トークンの番号
        A = (seg[None, :] == torch.arange(K, device=h.device)[:, None]).to(h.dtype)  # (K, T')
        s = torch.einsum("kt,btd->bkd", A, x)
        c = torch.einsum("kt,bt->bk", A, valid)
        pred = self.aud_distill((s / c.clamp(min=1).unsqueeze(-1)).float()).float()
        use = (torch.arange(K, device=h.device)[None, :] < tok_len[:, None]) & (c > 0)
        cos = F.cosine_similarity(pred, tok.float(), dim=-1)
        return ((1 - cos) * use).sum() / use.sum().clamp(min=1)

    @torch.no_grad()
    def text_embedding(self, texts: list[str]) -> torch.Tensor:
        """凍結した MiniLM (テキストの経路) の文埋め込み (L2 正規化、(len(texts), d))。名前ごとにキャッシュする。"""
        new = [t for t in dict.fromkeys(texts) if t not in self._teacher_cache]
        if new:
            dev = self.cls_sep.device
            tok = self.base.tokenizer(new, padding=True, truncation=True, max_length=128, return_tensors="pt")
            tok = {k: v.to(dev) for k, v in tok.items()}
            h = self.base.text_model(**tok).last_hidden_state.float()
            for t, e in zip(new, self.pool(h, tok["attention_mask"])):
                self._teacher_cache[t] = e
        return torch.stack([self._teacher_cache[t] for t in texts])

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()          # 凍結部分は常に eval (MiniLM の FFN の複製も dropout なし)
        return self

    def trainable_state_dict(self) -> dict:
        return {k: v for k, v in self.state_dict().items()
                if not k.startswith("base.") or ".experts." in k}


class _PromptView:
    """train_vp.evaluate / train_ap.evaluate に OmniPromptPilot を渡すための薄い包み (model(img, …) と .base)。"""

    def __init__(self, model: OmniPromptPilot, modality: str):
        self.m, self.base = model, model.base
        self.fn = model.forward_image if modality == "image" else model.forward_audio

    def eval(self):
        self.m.eval()
        return self

    def __call__(self, *args):
        return self.fn(*args)


def presence_score(logits: torch.Tensor, topk: int = 0) -> torch.Tensor:
    """パッチのロジット (B, N) → 画像全体の「写っている」スコア (B,) = log mean exp(z)。
    σ(score) が写っている確率。softmax の損失はロジットの全体の高さに無関係なので、高さはこれで決める。
    topk > 0 なら上位 topk パッチだけの log mean exp。全パッチの平均だと小さい物体ほど物体のロジットを
    高く上げる必要があり (+ log(1/面積))、CE が物体と背景の差を保つので背景まで底上げされる。上位だけなら
    物体の面積によらず、背景には presence の勾配がかからない。
    モデルの属性 presence_topk (train.py の --presence-topk、test.load_tiny が ckpt から設定) を渡す。"""
    z = logits.float()
    if topk and topk < z.shape[-1]:
        z = z.topk(topk, dim=-1).values
    return torch.logsumexp(z, dim=-1) - math.log(z.shape[-1])


def bbox_to_patch_dist(
    bboxes:    torch.Tensor,   # (B, 4) [x1, y1, x2, y2] in [0, 1]
    grid_size: int,
) -> torch.Tensor:
    """
    bbox の overlap 面積から patch の確率分布 (B, grid_size**2) を作る。
    各 patch について bbox との intersection 面積を計算し正規化。
    """
    B      = bboxes.shape[0]
    g      = grid_size
    device = bboxes.device

    t   = torch.arange(g, device=device, dtype=torch.float32)
    px1 = (t / g).view(1, 1, g)        # (1, 1, g) 各列の左端
    px2 = ((t + 1) / g).view(1, 1, g)
    py1 = (t / g).view(1, g, 1)        # (1, g, 1) 各行の上端
    py2 = ((t + 1) / g).view(1, g, 1)

    bx1 = bboxes[:, 0].view(B, 1, 1)
    by1 = bboxes[:, 1].view(B, 1, 1)
    bx2 = bboxes[:, 2].view(B, 1, 1)
    by2 = bboxes[:, 3].view(B, 1, 1)

    overlap_x = (torch.min(bx2, px2) - torch.max(bx1, px1)).clamp(min=0)  # (B, 1, g)
    overlap_y = (torch.min(by2, py2) - torch.max(by1, py1)).clamp(min=0)  # (B, g, 1)

    area = (overlap_x * overlap_y).reshape(B, g * g)                       # (B, g*g)
    return area / area.sum(dim=-1, keepdim=True).clamp(min=1e-8)


class MaskCache:
    """
    学習データの物体マスクの被覆率 (tools/precompute_mask.py)。教師キャッシュと同じ行番号で引く。
      mask.dat     (M, grid*grid) float16  各パッチのうちマスクが占める割合
      mask_idx.npy (N,) int32              行 → mask.dat の行 (-1 = マスクなし)
    全体を RAM に読む (数百 MB)。
    """

    def __init__(self, cache_dir: str):
        import json, os
        import numpy as np
        with open(os.path.join(cache_dir, "meta.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        M, g = self.meta["n_masks"], self.meta["grid"]
        self.grid = g
        self.mask = torch.from_numpy(np.array(
            np.memmap(os.path.join(cache_dir, "mask.dat"), dtype="float16", mode="r", shape=(M, g * g))))
        self.idx = torch.from_numpy(np.load(os.path.join(cache_dir, "mask_idx.npy")).astype(np.int64))

    def get(self, rows, device) -> tuple[torch.Tensor, torch.Tensor]:
        """(被覆率 (B, grid*grid) float32, マスクあり (B,) bool)。マスクなしの行の被覆率は 0。"""
        rows = torch.as_tensor(rows, dtype=torch.long).cpu()
        mi   = self.idx[rows]
        has  = mi >= 0
        cov  = self.mask[mi.clamp(min=0)].float()
        cov[~has] = 0.0
        return cov.to(device, non_blocking=True), has.to(device, non_blocking=True)


# ─── TeacherCache ─────────────────────────────────────────────────────────────
class TeacherCache:
    """
    事前計算済み SteerViT 教師出力を保持する numpy memmap ベースのキャッシュ。

    キャッシュディレクトリ構成 (tools/precompute_teacher.py):
      meta.json  - メタデータ (n_samples, teacher_grid, index_mode, has_attn, attn_grid, n_blocks, ca_blocks, ...)
      soft.dat   - (N, teacher_grid**2) float16  SteerViT ヒートマップ (softmax)
      sa.dat     - (N, n_blocks, attn_grid**2) float16       各ブロックの CLS→patch 分布 (sa_cls_dist)
      ca.dat     - (N, len(ca_blocks), attn_grid**2) float16  GCA があるブロックの内容語 CA 分布 (ca_content_dist)
    attn は生徒のグリッド (attn_grid) に補間済み。has_attn=True は全行の計算が終わってから書かれる。
    旧形式 (ca.dat が (N, n_blocks, T) で ca_valid を持つ) も読める。
    """

    def __init__(self, cache_dir: str, in_memory: bool = False):
        import json, os
        import numpy as np
        self._np = np
        meta_path = os.path.join(cache_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Teacher cache not found: {meta_path}")
        with open(meta_path, encoding="utf-8") as f:
            self.meta = json.load(f)

        N = self.meta["n_samples"]
        self.teacher_grid = self.meta["teacher_grid"]
        self.soft = np.memmap(
            os.path.join(cache_dir, "soft.dat"), dtype="float16", mode="r", shape=(N, self.teacher_grid ** 2)
        )
        sa_path = os.path.join(cache_dir, "sa.dat")
        self.has_attn = bool(self.meta.get("has_attn", os.path.exists(sa_path)))
        self.sa = self.ca = None
        if self.has_attn:
            B  = self.meta["n_blocks"]
            Ta = self.meta.get("attn_grid", self.teacher_grid) ** 2
            if "ca_blocks" in self.meta:
                self.ca_blocks = list(self.meta["ca_blocks"])
            else:
                self.ca_blocks = [i for i, v in enumerate(self.meta["ca_valid"]) if v]
            n_ca = len(self.ca_blocks) if "ca_blocks" in self.meta else B
            self._ca_compact = "ca_blocks" in self.meta
            self.sa = np.memmap(sa_path, dtype="float16", mode="r", shape=(N, B, Ta))
            self.ca = np.memmap(os.path.join(cache_dir, "ca.dat"), dtype="float16", mode="r", shape=(N, n_ca, Ta))
        if in_memory:
            # HDD 上の memmap へのランダム読みは遅い (attn 込みで ~42GB) ので、先頭で RAM に順次読み込む
            self.soft = self._load_ram(self.soft)
            if self.has_attn:
                self.sa = self._load_ram(self.sa)
                self.ca = self._load_ram(self.ca)
        self.ca_valid = self.meta.get("ca_valid", [])

    def _load_ram(self, mm, chunk_bytes: int = 256 << 20):
        # memmap 経由だと 4KB 単位のページフォルトになり HDD で極端に遅いので、大きな read で順次読む
        import time
        out = self._np.empty(mm.shape, dtype=mm.dtype)
        buf = memoryview(out.reshape(-1).view(self._np.uint8))
        t0 = time.time()
        with open(mm.filename, "rb", buffering=0) as f:
            pos = 0
            while pos < len(buf):
                n = f.readinto(buf[pos:pos + chunk_bytes])
                if not n:
                    raise IOError(f"short read: {mm.filename} {pos}/{len(buf)}")
                pos += n
        print(f"  teacher cache RAM 読み込み: {mm.filename} {out.nbytes / 2**30:.1f}GB  {time.time() - t0:.0f}s", flush=True)
        return out

    def get_soft(self, indices: list[int], device) -> torch.Tensor:
        arr = self._np.array(self.soft[indices], dtype=self._np.float32)
        return torch.from_numpy(arr).to(device)

    def get_attn(self, indices: list[int], device) -> tuple[list, list]:
        """(sa_maps, ca_maps): ブロックごとの (B_batch, T) float32 分布、CA がないブロックは None。"""
        if not self.has_attn:
            raise RuntimeError("このキャッシュには SA/CA がありません (precompute_teacher.py --attn-only で追加)")
        idx = self._np.sort(self._np.asarray(indices))
        order = self._np.argsort(self._np.argsort(self._np.asarray(indices)))  # 元の順に戻す
        sa_arr = self._np.array(self.sa[idx], dtype=self._np.float32)[order]
        ca_arr = self._np.array(self.ca[idx], dtype=self._np.float32)[order]
        n_blocks = sa_arr.shape[1]
        sa_maps = [torch.from_numpy(sa_arr[:, i, :]).to(device) for i in range(n_blocks)]
        ca_maps: list = [None] * n_blocks
        for j, b in enumerate(self.ca_blocks):
            ca_maps[b] = torch.from_numpy(ca_arr[:, j if self._ca_compact else b, :]).to(device)
        return sa_maps, ca_maps


class MultiTeacherCache:
    """
    複数データセットのキャッシュを結合して扱う TeacherCache。
    --dataset all 使用時に cache_root/{refcoco,refcoco+,...} のサブディレクトリを束ねる。
    グローバルインデックスは build_loaders の ConcatDataset と同じ順序でオフセット計算する。
    """

    _DEFAULT_ORDER = ["refcoco", "refcoco+", "refcocog", "vg", "gqa"]

    def __init__(self, cache_root: str, dataset_names: list | None = None):
        import os
        names = dataset_names if dataset_names is not None else self._DEFAULT_ORDER
        self._caches: list[TeacherCache] = []
        offsets = [0]
        for name in names:
            c = TeacherCache(os.path.join(cache_root, name))
            self._caches.append(c)
            offsets.append(offsets[-1] + c.meta["n_samples"])
        self._offsets = offsets[:-1]
        first = self._caches[0]
        self.teacher_grid = first.teacher_grid
        self.ca_valid     = first.ca_valid
        self.has_attn     = all(c.has_attn for c in self._caches)
        self.meta = {
            "n_samples": offsets[-1],
            "has_attn":  self.has_attn,
        }

    def _lookup(self, indices: list) -> list:
        offsets = self._offsets
        n = len(self._caches)
        out = []
        for g in indices:
            ci = n - 1
            for i in range(n - 1, -1, -1):
                if g >= offsets[i]:
                    ci = i
                    break
            out.append((ci, g - offsets[ci]))
        return out

    def get_soft(self, indices: list, device) -> torch.Tensor:
        import numpy as np
        T = self.teacher_grid ** 2
        arr = np.empty((len(indices), T), dtype=np.float32)
        for pos, (ci, li) in enumerate(self._lookup(indices)):
            arr[pos] = self._caches[ci].soft[li].astype(np.float32)
        return torch.from_numpy(arr).to(device)

    def get_attn(self, indices: list, device) -> tuple:
        if not self.has_attn:
            raise RuntimeError("このキャッシュには SA/CA データが含まれていません")
        import numpy as np
        T = self.teacher_grid ** 2
        n_blocks = self._caches[0].sa.shape[1]
        sa_arr = np.empty((len(indices), n_blocks, T), dtype=np.float32)
        ca_arr = np.empty((len(indices), n_blocks, T), dtype=np.float32)
        for pos, (ci, li) in enumerate(self._lookup(indices)):
            sa_arr[pos] = self._caches[ci].sa[li].astype(np.float32)
            ca_arr[pos] = self._caches[ci].ca[li].astype(np.float32)
        sa_maps = [torch.from_numpy(sa_arr[:, i, :]).to(device) for i in range(n_blocks)]
        ca_maps = [
            torch.from_numpy(ca_arr[:, i, :]).to(device) if self.ca_valid[i] else None
            for i in range(n_blocks)
        ]
        return sa_maps, ca_maps


# ─── Attention distillation helpers ──────────────────────────────────────────
@torch.no_grad()
def _teacher_forward_collect(
    sv_teacher,
    imgs: torch.Tensor,
    texts: list[str],
    teacher_img_size: int,
    num_prefix_t: int,
) -> tuple[torch.Tensor, list, list]:
    """
    教師の 1 回の forward で (soft_heatmap, sa_dists, ca_dists) を返す。
      soft_heatmap: (B, tg*tg)
      sa_dists[i] : (B, tg*tg) 各ブロックの CLS→patch 分布 (sa_cls_dist)
      ca_dists[i] : (B, tg*tg) GCA があるブロックの内容語 CA 分布 (ca_content_dist)、ないブロックは None
    """
    teacher_imgs = F.interpolate(
        imgs, size=(teacher_img_size, teacher_img_size),
        mode="bicubic", align_corners=False,
    )
    blocks = sv_teacher.vision_model.trunk.blocks
    tok = sv_teacher.tokenizer(list(texts), padding=True, truncation=True, max_length=512, return_tensors="pt")
    text_mask = tok["attention_mask"].bool().to(imgs.device)

    for blk in blocks:
        _patch_sa_capture(blk.attn)
        gca = getattr(blk, "gated_cross_attn", None)
        if gca is not None:
            gca.cross_attn.save_attn = True
    try:
        tf = sv_teacher.forward(teacher_imgs, list(texts))
    finally:
        sa_raw, ca_raw = [], []
        for blk in blocks:
            sa_raw.append(_unpatch_sa_capture(blk.attn))
            gca = getattr(blk, "gated_cross_attn", None)
            if gca is not None:
                ca_raw.append(gca.cross_attn.attn_map)
                gca.cross_attn.save_attn = False
                gca.cross_attn.attn_map = None
            else:
                ca_raw.append(None)

    sa_dists = [sa_cls_dist(a, num_prefix_t) for a in sa_raw]
    ca_dists = [None if a is None else ca_content_dist(a, num_prefix_t, text_mask) for a in ca_raw]
    tp      = tf[:, num_prefix_t:, :]
    logits  = sv_teacher.lin_seg_head(tp).squeeze(-1)
    soft    = F.softmax(logits.float(), dim=-1)
    return soft, sa_dists, ca_dists


class AttnDistilLoss(nn.Module):
    """
    ブロックごとの attention map 蒸留 (KL(teacher || student))。ブロック番号で対応を取る。

    SA: 各ブロックの CLS→patch attention (head 平均、prefix/register token 除外、正規化)
    CA: GCA の patch→text attention のうち「内容語」(先頭・末尾の特殊 token と padding 以外) への
        質量を patch ごとに取った分布。教師に GCA がないブロック (SteerViT は偶数ブロック) は飛ばす。
    教師の分布 (live: 24×24 / cache: 生徒グリッドに補間済み) は生徒グリッドに bilinear 補間して比べる。
    """

    def __init__(self, student_grid: int, num_prefix_s: int):
        super().__init__()
        self.sg           = student_grid
        self.num_prefix_s = num_prefix_s

    @staticmethod
    def _kl(t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        t = t.float()
        return (t * ((t + 1e-8).log() - (s.float() + 1e-8).log())).sum(dim=-1).mean()

    def _loss(self, t_maps: list, s_dists: list) -> torch.Tensor:
        terms = [self._kl(align_dist(t, self.sg), s)
                 for t, s in zip(t_maps, s_dists) if t is not None and s is not None]
        if not terms:
            return torch.zeros((), device=s_dists[0].device if s_dists and s_dists[0] is not None else "cpu")
        return torch.stack(terms).mean()

    def forward(
        self,
        sa_t: list, ca_t: list,          # 教師: ブロックごとの (B, T) 分布 or None
        sa_s: list, ca_s: list,          # 生徒: 生の attention (B,H,1,N_all) / (B,H,N_q,L)
        text_mask: torch.Tensor,         # 生徒の (B, L) 有効 token
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sa_sd = [None if a is None else sa_cls_dist(a, self.num_prefix_s) for a in sa_s]
        ca_sd = [None if a is None else ca_content_dist(a, self.num_prefix_s, text_mask) for a in ca_s]
        return self._loss(sa_t, sa_sd), self._loss(ca_t, ca_sd)


# ─── SteerViT heatmap utility ─────────────────────────────────────────────────
@torch.no_grad()
def steervit_heatmap_from_text(
    sv,
    full_imgs:  torch.Tensor,
    texts:      list[str],
    num_prefix: int,
) -> torch.Tensor:
    """RoBERTa 全トークン列を使って softmax heatmap (B, N_patches) を返す。"""
    img_feats   = sv.forward(full_imgs, texts)
    patch_feats = img_feats[:, num_prefix:, :]
    logits      = sv.lin_seg_head(patch_feats).squeeze(-1)
    return F.softmax(logits, dim=-1)


# ─── Heatmap Soft CE Loss ─────────────────────────────────────────────────────
class HeatmapSoftCELoss(nn.Module):
    """
    Patch-wise Soft Cross-Entropy loss。

    teacher_mode:
      "steervit" : SteerViT pretrained の heatmap のみ (デフォルト)
      "bbox"     : GT bbox overlap から作った patch 分布のみ (SteerViT 不要)
      "both"     : SteerViT + bbox の平均

    Teacher SteerViT (sv_teacher, 完全凍結):
      入力画像を teacher_img_size にリサイズしてから forward。
      "bbox" モードでは sv_teacher は使用しない (None 可)。

    Student (sv, TinySteerViT):
      texts → DistilRoBERTa → connector → GatedCrossAttn → lin_seg_head → logits [grad]

    Loss: SoftCE(student_logits, teacher_soft)
    """

    def __init__(
        self,
        sv,
        sv_teacher,                        # "bbox" / cache モード時は None 可
        grid_size:         int            = TINY_VIT_GRID,
        teacher_grid_size: int            = STEERVIT_GRID,
        teacher_img_size:  int            = STEERVIT_IMG_SIZE,
        teacher_mode:      str            = "steervit",  # "steervit" | "bbox" | "both"
        attn_weight:       float          = 0.0,
        sa_weight:         float          = 1.0,
        ca_weight:         float          = 1.0,
        teacher_cache:     "TeacherCache | None" = None,  # 事前計算済みキャッシュ
        mid_sup_blocks:    "list[int] | None" = None,     # 中間層の教師づけをするブロック
        mid_sup_weight:    float          = 0.0,
        mask_cache:        "MaskCache | None" = None,     # 教師を物体マスクで絞る (キャッシュ使用時のみ)
        mask_eps:          float          = 0.1,
    ):
        assert teacher_mode in ("steervit", "bbox", "both")
        super().__init__()
        self.sv                = sv
        self.sv_teacher        = sv_teacher
        self.teacher_cache     = teacher_cache
        self.grid_size         = grid_size
        self.teacher_grid_size = teacher_grid_size
        self.teacher_img_size  = teacher_img_size
        self.teacher_mode      = teacher_mode
        self.attn_weight       = attn_weight
        self.sa_weight         = sa_weight
        self.ca_weight         = ca_weight
        self.num_prefix        = sv.vision_model.trunk.num_prefix_tokens
        if sv_teacher is not None:
            self.teacher_num_prefix = sv_teacher.vision_model.trunk.num_prefix_tokens
        elif teacher_cache is not None:
            self.teacher_num_prefix = teacher_cache.meta.get("teacher_num_prefix", 1)
        else:
            self.teacher_num_prefix = 1

        self.attn_distil: AttnDistilLoss | None = None
        use_cache_attn = teacher_cache is not None and teacher_cache.has_attn
        if attn_weight > 0.0 and teacher_mode in ("steervit", "both"):
            if sv_teacher is not None or use_cache_attn:
                self.attn_distil = AttnDistilLoss(student_grid=grid_size, num_prefix_s=self.num_prefix)

        # 中間層の教師づけ (deep supervision): 指定ブロックの出力に final norm + lin_seg_head をかけた
        # ヒートマップ (logit lens) も最終層と同じ教師ヒートマップに合わせる。学習時のみ (val loss は最終層のみ)。
        self.mid_sup_blocks = sorted(mid_sup_blocks or []) if mid_sup_weight > 0 else []
        self.mid_sup_weight = mid_sup_weight

        # 教師ヒートマップの物体マスクによる絞り込み: q' ∝ q · (被覆率 + eps)。マスクのない行 (VG) は q のまま
        self.mask_cache = mask_cache
        self.mask_eps   = mask_eps
        if mask_cache is not None:
            if teacher_mode != "steervit" or teacher_cache is None:
                raise ValueError("mask_cache は teacher_mode='steervit' + teacher_cache のときのみ使える")
            if mask_cache.grid != grid_size:
                raise ValueError(f"mask_cache のグリッド ({mask_cache.grid}) が生徒 ({grid_size}) と違う")
        if self.mid_sup_blocks:
            vm = sv.vision_model
            if not hasattr(vm, "capture_blocks"):
                raise ValueError("中間層の教師づけは ViT 系のみ対応")
            n_blk = len(vm.trunk.blocks)
            if self.mid_sup_blocks[0] < 0 or self.mid_sup_blocks[-1] >= n_blk - 1:
                raise ValueError(f"mid_sup_blocks は 0..{n_blk - 2} (最終ブロックは通常の損失): {self.mid_sup_blocks}")

        # 最後の forward で記録する内訳 (ログ用)
        self.last_mid_loss:     float = 0.0
        self.last_heatmap_loss: float = 0.0
        self.last_sa_loss:      float = 0.0
        self.last_ca_loss:      float = 0.0

    @staticmethod
    def _soft_ce(student_logits: torch.Tensor, teacher_soft: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(student_logits, dim=-1)
        return -(teacher_soft * log_p).sum(dim=-1).mean()

    def _adapt_steervit(self, teacher_soft: torch.Tensor) -> torch.Tensor:
        """SteerViT heatmap (B, tg*tg) → (B, g*g) via bilinear interp."""
        tg, g = self.teacher_grid_size, self.grid_size
        if tg == g:
            return teacher_soft
        B    = teacher_soft.shape[0]
        heat = teacher_soft.reshape(B, 1, tg, tg)
        heat = F.interpolate(heat, size=(g, g), mode="bilinear", align_corners=False)
        heat = heat.reshape(B, g * g)
        return heat / heat.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def _steervit_soft(self, full_imgs: torch.Tensor, texts: list[str]) -> torch.Tensor:
        teacher_imgs = F.interpolate(
            full_imgs,
            size=(self.teacher_img_size, self.teacher_img_size),
            mode="bicubic", align_corners=False,
        )
        tf       = self.sv_teacher.forward(teacher_imgs, list(texts))
        tp       = tf[:, self.teacher_num_prefix:, :]
        logits   = self.sv_teacher.lin_seg_head(tp).squeeze(-1)
        soft     = F.softmax(logits, dim=-1)
        return self._adapt_steervit(soft)

    def forward(
        self,
        full_imgs:   torch.Tensor,                    # (B, 3, H, W)
        texts:       list[str],
        bboxes:      torch.Tensor | None = None,      # (B, 4) [x1,y1,x2,y2] in [0,1]
        sample_ids:  list[int]    | None = None,      # キャッシュインデックス
        compute_attn: bool               = True,      # False でアテンション収集をスキップ
    ) -> torch.Tensor:
        use_attn  = self.attn_distil is not None and compute_attn
        use_cache = self.teacher_cache is not None and sample_ids is not None
        device    = full_imgs.device

        with torch.no_grad():
            if use_cache and self.teacher_mode in ("steervit", "both"):
                # ─ キャッシュから教師出力をロード ────────────────────────────
                raw_soft = self.teacher_cache.get_soft(sample_ids, device)
                teacher_soft = self._adapt_steervit(raw_soft)
                if use_attn:
                    sa_t, ca_t = self.teacher_cache.get_attn(sample_ids, device)
                if self.mask_cache is not None:
                    cov, has = self.mask_cache.get(sample_ids, device)
                    w = torch.where(has.unsqueeze(-1), cov + self.mask_eps, torch.ones_like(cov))
                    teacher_soft = teacher_soft * w
                    teacher_soft = teacher_soft / teacher_soft.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                if self.teacher_mode == "both":
                    assert bboxes is not None, "both モードには bboxes が必要"
                    bbox_soft    = bbox_to_patch_dist(bboxes.to(device), self.grid_size)
                    teacher_soft = 0.5 * (teacher_soft + bbox_soft)

            elif self.teacher_mode == "steervit":
                if use_attn:
                    raw_soft, sa_t, ca_t = _teacher_forward_collect(
                        self.sv_teacher, full_imgs, texts,
                        self.teacher_img_size, self.teacher_num_prefix,
                    )
                    teacher_soft = self._adapt_steervit(raw_soft)
                else:
                    teacher_soft = self._steervit_soft(full_imgs, texts)

            elif self.teacher_mode == "bbox":
                assert bboxes is not None, "bbox モードには bboxes が必要"
                teacher_soft = bbox_to_patch_dist(
                    bboxes.to(device), self.grid_size
                )

            else:  # "both"
                assert bboxes is not None, "both モードには bboxes が必要"
                if use_attn:
                    raw_soft, sa_t, ca_t = _teacher_forward_collect(
                        self.sv_teacher, full_imgs, texts,
                        self.teacher_img_size, self.teacher_num_prefix,
                    )
                    sv_soft = self._adapt_steervit(raw_soft)
                else:
                    sv_soft = self._steervit_soft(full_imgs, texts)
                bbox_soft    = bbox_to_patch_dist(bboxes.to(full_imgs.device), self.grid_size)
                teacher_soft = 0.5 * (sv_soft + bbox_soft)

        # Student forward (+ attn maps if needed)
        use_mid = bool(self.mid_sup_blocks) and compute_attn
        vm = self.sv.vision_model
        if hasattr(vm, "capture_blocks"):
            vm.capture_blocks = tuple(self.mid_sup_blocks) if use_mid else ()
        if use_attn:
            sf, sa_s, ca_s = self.sv.forward(full_imgs, list(texts), return_attn=True)
        else:
            sf = self.sv.forward(full_imgs, list(texts))

        sp       = sf[:, self.num_prefix:, :]
        s_logits = self.sv.lin_seg_head(sp).squeeze(-1)
        self.last_logits = s_logits          # presence の損失用 (グラフ付き)
        heatmap_loss = self._soft_ce(s_logits, teacher_soft)

        self.last_heatmap_loss = heatmap_loss.item()
        self.last_sa_loss      = 0.0
        self.last_ca_loss      = 0.0
        self.last_mid_loss     = 0.0
        total = heatmap_loss

        if use_mid:
            mids = []
            for b in self.mid_sup_blocks:
                h = vm.trunk.norm(vm.captured[b])[:, self.num_prefix:, :]
                mids.append(self._soft_ce(self.sv.lin_seg_head(h).squeeze(-1), teacher_soft))
            vm.captured = {}
            mid_loss = torch.stack(mids).mean()
            self.last_mid_loss = mid_loss.item()
            total = total + self.mid_sup_weight * mid_loss

        if use_attn:
            sa_loss, ca_loss = self.attn_distil(sa_t, ca_t, sa_s, ca_s, self.sv._last_text_mask)
            self.last_sa_loss = sa_loss.item()
            self.last_ca_loss = ca_loss.item()
            attn_total = self.sa_weight * sa_loss + self.ca_weight * ca_loss
            total = total + self.attn_weight * attn_total

        return total


# ─── 動作確認 ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    for ve in ("vit_tiny", "fastvit_t8", "efficientformerv2_s0", "mobilevit_xxs"):
        print(f"\n--- vision_encoder={ve} ---")
        sv = TinySteerViT(pretrained_backbone=False, vision_encoder=ve).to(device)
        for name, p in sv.named_parameters():
            p.requires_grad_(any(k in name for k in ("connector", "gated_cross_attn", "lin_seg_head")))

        crit = HeatmapSoftCELoss(
            sv=sv, sv_teacher=None,
            grid_size=sv.grid_size, teacher_mode="bbox",
        ).to(device)

        B    = 2
        imgs = torch.randn(B, 3, sv.img_size, sv.img_size, device=device)
        txts = ["cat", "dog"]
        bboxes = torch.tensor([[0.1, 0.1, 0.5, 0.5], [0.3, 0.3, 0.9, 0.9]], device=device)

        loss = crit(imgs, txts, bboxes=bboxes)
        loss.backward()
        n_grad = sum(1 for p in sv.parameters() if p.requires_grad and p.grad is not None)
        print(f"  img={sv.img_size}px  grid={sv.grid_size}  tokens={sv.num_img_tokens}")
        print(f"  loss={loss.item():.4f}  params with grad: {n_grad}")
    print("\nOK ✓")
