"""
Foveal DETR Decoder — aViT の中心窩グリンプストークンを直接受け取る軽量 DETR デコーダ

前提:
  - 注視点 (fixation) は外部ポリシーで決定済み
  - エンコーダ (aViT) が出した中心窩トークンと、その各トークンの位置・パッチサイズが既知

軽量化の工夫:
  1. 中心窩パターンそのものを多スケール特徴として扱う → FPN / ハイブリッドエンコーダ不要
  2. deformable attention を使わず、少数トークンへの通常 cross-attention (SDPA) で済ませる
  3. クエリ数を少なくする (top-K 選択 + 注視物体用の中心アンカークエリ 1 本)
  4. クエリの参照 box に基づくガウス型の幾何バイアスを attention に加える
     → 局所に注目しやすくなり、少層・小次元でも収束しやすい
  5. 座標はすべて「注視点基準・最小パッチサイズ単位」の相対座標
     → 平行移動・スケールに対してほぼ不変になり、どの注視点でも同じ問題になる

Box 表現 (相対): (cx, cy, log w, log h)
  cx = (x - fix_x) / base_size,  w = width / base_size
  base_size = 中心窩の最も細かいパッチの一辺 (画素)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 座標変換ユーティリティ
# ---------------------------------------------------------------------------
def rel_to_xyxy(b_rel, fixation, base_size):
    """相対 box (cx, cy, logw, logh) -> 画像座標 xyxy (画素)
    b_rel: [B, Q, 4], fixation: [B, 2], base_size: [B]
    """
    s = base_size.view(-1, 1, 1)
    c = b_rel[..., :2] * s + fixation[:, None, :]
    wh = b_rel[..., 2:].clamp(-10, 10).exp() * s
    return torch.cat([c - wh / 2, c + wh / 2], dim=-1)


def xyxy_to_rel(xyxy, fixation, base_size):
    """画像座標 xyxy -> 相対 box (損失計算で GT を変換する用)
    xyxy: [M, 4] (1 枚分), fixation: [2], base_size: スカラー
    """
    c = (xyxy[:, :2] + xyxy[:, 2:]) / 2
    wh = (xyxy[:, 2:] - xyxy[:, :2]).clamp(min=1e-3)
    return torch.cat([(c - fixation) / base_size, (wh / base_size).log()], dim=-1)


# ---------------------------------------------------------------------------
# 部品
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, i, h, o, n=2):
        super().__init__()
        dims = [i] + [h] * (n - 1) + [o]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x):
        for k, l in enumerate(self.layers):
            x = l(x)
            if k < len(self.layers) - 1:
                x = F.relu(x)
        return x


class Attention(nn.Module):
    """attn_bias (float, [B, H, Q, N]) を受け取れる最小限の multi-head attention"""

    def __init__(self, d, heads, kv_external=False):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q = nn.Linear(d, d)
        self.kv_external = kv_external  # True: K/V は外で事前計算済み
        if not kv_external:
            self.k = nn.Linear(d, d)
            self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.dh).transpose(1, 2)

    def forward(self, q, k, v, attn_bias=None):
        B, Q, D = q.shape
        q = self.split(self.q(q))
        if not self.kv_external:
            k, v = self.split(self.k(k)), self.split(self.v(v))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        return self.o(out.transpose(1, 2).reshape(B, Q, D))


class DecoderLayer(nn.Module):
    def __init__(self, d, heads, ffn):
        super().__init__()
        self.self_attn = Attention(d, heads)
        self.cross_attn = Attention(d, heads, kv_external=True)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.ReLU(inplace=True), nn.Linear(ffn, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, tgt, qpos, mem_k, mem_v, bias):
        q = tgt + qpos
        tgt = self.n1(tgt + self.self_attn(q, q, tgt))
        tgt = self.n2(tgt + self.cross_attn(tgt + qpos, mem_k, mem_v, bias))
        return self.n3(tgt + self.ffn(tgt))


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------
class FovealDETRDecoder(nn.Module):
    def __init__(
        self,
        in_dim=768,          # aViT エンコーダの出力次元 (ViT-B: 768)
        d=128,               # デコーダ内部次元
        heads=4,
        num_layers=3,
        ffn=256,
        num_classes=80,
        num_select=16,       # top-K で選ぶクエリ数
        center_query=True,   # 注視物体用のアンカークエリ
        share_kv=True,       # 全層で cross-attn の K/V を共有 (軽量化)
    ):
        super().__init__()
        self.d, self.h, self.L = d, heads, num_layers
        self.num_select, self.center_query, self.share_kv = num_select, center_query, share_kv
        self.num_classes = num_classes

        # 入力射影 + 幾何埋め込み (相対 x, 相対 y, log パッチサイズ = リングのレベル)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d))
        self.geo_embed = MLP(3, d, d, 2)

        # K/V 射影 (共有 or 層ごと)
        n_kv = 1 if share_kv else num_layers
        self.k_proj = nn.ModuleList(nn.Linear(d, d) for _ in range(n_kv))
        self.v_proj = nn.ModuleList(nn.Linear(d, d) for _ in range(n_kv))

        # クエリ選択用ヘッド (RT-DETR の query selection 相当)
        self.enc_cls = nn.Linear(d, num_classes)
        self.enc_box = MLP(d, d, 4, 2)

        # 中心アンカークエリ
        if center_query:
            self.cq_content = nn.Parameter(torch.zeros(1, 1, d))
            self.cq_ref = nn.Parameter(torch.tensor([[[0.0, 0.0, math.log(4.0), math.log(4.0)]]]))

        # デコーダ層 + 参照 box からのクエリ位置埋め込み
        self.layers = nn.ModuleList(DecoderLayer(d, heads, ffn) for _ in range(num_layers))
        self.ref_embed = MLP(4, d, d, 2)

        # 出力ヘッド (全層共有で軽量化)
        self.cls_head = nn.Linear(d, num_classes)
        self.box_head = MLP(d, d, 4, 3)

        # 幾何バイアスの強さ (ヘッドごと)。初期値をばらつかせて
        # 「局所を見るヘッド」と「広く見るヘッド」を両方持たせる
        init = torch.linspace(-4.0, 0.5, heads)  # softplus 後で ≈ 0.02 〜 0.97
        self.geo_alpha = nn.Parameter(init)

        self._reset()

    def _reset(self):
        prior = 0.01
        b = -math.log((1 - prior) / prior)
        nn.init.constant_(self.cls_head.bias, b)
        nn.init.constant_(self.enc_cls.bias, b)
        for m in (self.box_head, self.enc_box):
            nn.init.zeros_(m.layers[-1].weight)
            nn.init.zeros_(m.layers[-1].bias)

    # ------------------------------------------------------------------
    def _geo_bias(self, ref, tok_rel, pad_mask):
        """参照 box を中心とするガウス型バイアス [B, H, Q, N]
        距離は参照 box の幅・高さで正規化 → 大きい物体ほど広く見る
        """
        wh = ref[..., 2:].clamp(-6, 6).exp()                         # [B,Q,2]
        diff = tok_rel[:, None, :, :] - ref[:, :, None, :2]          # [B,Q,N,2]
        dist2 = ((diff / wh[:, :, None, :]) ** 2).sum(-1)            # [B,Q,N]
        alpha = F.softplus(self.geo_alpha).view(1, -1, 1, 1)
        bias = -alpha * dist2[:, None]                               # [B,H,Q,N]
        if pad_mask is not None:
            bias = bias.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        return bias

    def forward(self, tokens, token_xy, token_size, fixation, base_size, pad_mask=None):
        """
        tokens:     [B, N, in_dim]  aViT エンコーダ出力 (現在のグリンプス)
        token_xy:   [B, N, 2]       各トークンの中心 (画像座標, 画素)
        token_size: [B, N]          各トークンが覆うパッチの一辺 (画素)
        fixation:   [B, 2]          注視点 (画像座標, 画素)
        base_size:  [B]             最も細かいパッチの一辺 (画素)
        pad_mask:   [B, N] bool     True = パディング (トークン数が可変のとき)
        """
        B, N, _ = tokens.shape
        s = base_size.view(B, 1, 1)
        tok_rel = (token_xy - fixation[:, None]) / s                          # [B,N,2]
        tok_ls = (token_size / base_size.view(B, 1)).log().unsqueeze(-1)      # [B,N,1]

        # --- メモリ (= 中心窩トークン) ---
        mem = self.in_proj(tokens) + self.geo_embed(torch.cat([tok_rel, tok_ls], -1))

        def kv(i):
            j = 0 if self.share_kv else i
            k = self.k_proj[j](mem).view(B, N, self.h, -1).transpose(1, 2)
            v = self.v_proj[j](mem).view(B, N, self.h, -1).transpose(1, 2)
            return k, v

        kv_cache = [kv(0)] * self.L if self.share_kv else [kv(i) for i in range(self.L)]

        # --- クエリ選択: トークンごとに分類 → top-K ---
        enc_logits = self.enc_cls(mem)                                        # [B,N,C]
        tok_anchor = torch.cat([tok_rel, tok_ls, tok_ls], -1)                 # [B,N,4]
        enc_boxes = tok_anchor + self.enc_box(mem)
        score = enc_logits.max(-1).values
        if pad_mask is not None:
            score = score.masked_fill(pad_mask, float("-inf"))
        K = min(self.num_select, N)
        idx = score.topk(K, dim=1).indices                                    # [B,K]
        gather = lambda x: x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))
        tgt = gather(mem).detach()
        ref = gather(enc_boxes).detach()

        if self.center_query:
            tgt = torch.cat([self.cq_content.expand(B, -1, -1), tgt], 1)
            ref = torch.cat([self.cq_ref.expand(B, -1, -1), ref], 1)

        # --- デコーダ (反復 box refinement) ---
        all_logits, all_boxes = [], []
        for i, layer in enumerate(self.layers):
            qpos = self.ref_embed(ref)
            bias = self._geo_bias(ref, tok_rel, pad_mask)
            tgt = layer(tgt, qpos, *kv_cache[i], bias)
            new_ref = ref + self.box_head(tgt)
            if self.training or i == self.L - 1:
                all_logits.append(self.cls_head(tgt))
                all_boxes.append(new_ref)
            ref = new_ref.detach()

        out = {
            "pred_logits": all_logits[-1],                                    # [B,Q,C]
            "pred_boxes_rel": all_boxes[-1],                                  # [B,Q,4]
            "pred_boxes_xyxy": rel_to_xyxy(all_boxes[-1], fixation, base_size),
        }
        if self.training:
            out["aux_outputs"] = [
                {"pred_logits": l, "pred_boxes_rel": b}
                for l, b in zip(all_logits[:-1], all_boxes[:-1])
            ]
            out["enc_outputs"] = {"pred_logits": enc_logits, "pred_boxes_rel": enc_boxes}
        return out


# ---------------------------------------------------------------------------
# 動作確認用: Segment This Thing 風の同心リング状中心窩トークンを合成
# ---------------------------------------------------------------------------
def make_foveal_layout(fix, base=8.0, rings=(6, 4, 4, 4)):
    """中心に base 画素パッチの正方グリッド、その外側にパッチサイズが倍々になる
    正方形のリングを置いた簡易レイアウト。戻り値: centers [N,2], sizes [N]
    rings[0] = 中心グリッドの一辺のパッチ数, 以降 = 各リングの幅 (パッチ数)
    """
    centers, sizes = [], []
    n0 = rings[0]
    half = n0 * base / 2
    for i in range(n0):
        for j in range(n0):
            centers.append((-half + (i + 0.5) * base, -half + (j + 0.5) * base))
            sizes.append(base)
    inner, p = half, base
    for r in rings[1:]:
        p *= 2
        outer = inner + r * p / 2  # リング幅: パッチ r/2 枚分
        n = int(round(2 * outer / p))
        for i in range(n):
            for j in range(n):
                x, y = -outer + (i + 0.5) * p, -outer + (j + 0.5) * p
                if max(abs(x), abs(y)) > inner:
                    centers.append((x, y))
                    sizes.append(p)
        inner = outer
    c = torch.tensor(centers) + torch.as_tensor(fix)
    return c, torch.tensor(sizes)


if __name__ == "__main__":
    import time
    from torch.utils.flop_counter import FlopCounterMode

    torch.manual_seed(0)
    fix = torch.tensor([320.0, 240.0])
    xy, sz = make_foveal_layout(fix)
    N = xy.shape[0]
    B = 1
    tokens = torch.randn(B, N, 768)
    args = (tokens, xy[None].expand(B, -1, -1), sz[None].expand(B, -1),
            fix[None].expand(B, -1), torch.full((B,), 8.0))

    print(f"tokens per glimpse: N = {N}  (field of view ≈ {2*xy[:,0].sub(fix[0]).abs().max().item()+sz.max().item():.0f} px)")

    for name, cfg in {
        "tiny  (d=96,  L=2)": dict(d=96, heads=4, num_layers=2, ffn=192, num_select=8),
        "small (d=128, L=3)": dict(d=128, heads=4, num_layers=3, ffn=256, num_select=16),
        "base  (d=256, L=4)": dict(d=256, heads=8, num_layers=4, ffn=512, num_select=30),
    }.items():
        m = FovealDETRDecoder(**cfg).eval()
        params = sum(p.numel() for p in m.parameters())
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc:
                out = m(*args)
            for _ in range(10):
                m(*args)
            t = time.perf_counter()
            for _ in range(100):
                m(*args)
            ms = (time.perf_counter() - t) * 10
        print(f"{name}: params {params/1e6:.2f} M | {fc.get_total_flops()/2/1e6:.1f} M MACs | "
              f"CPU {ms:.2f} ms | Q = {out['pred_logits'].shape[1]}")

    # --- 学習経路の確認: 中心クエリを GT box に合わせ込めるか (勾配が通るか) ---
    m = FovealDETRDecoder().train()
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    gt_xyxy = torch.tensor([[290.0, 200.0, 360.0, 290.0]])
    gt_rel = xyxy_to_rel(gt_xyxy, fix, 8.0)
    for step in range(200):
        out = m(*args)
        loss = F.l1_loss(out["pred_boxes_rel"][0, :1], gt_rel)
        loss = loss + sum(F.l1_loss(a["pred_boxes_rel"][0, :1], gt_rel) for a in out["aux_outputs"])
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        pred = m(*args)["pred_boxes_xyxy"][0, 0]
    print(f"overfit check: GT {gt_xyxy[0].tolist()} -> pred {[round(v, 1) for v in pred.tolist()]}")
