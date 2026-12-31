"""
image_prompt.py - 見本画像 + 枠で「囲んだもの」(物・部分・色・素材・模様・状態・まったく同じ物) を探す MiniPilot-Omni (docs/image_prompt.md)

      見本 224px (枠の 2 倍の範囲) → 畳み込みの入口 (14×14 トークン) → MiniLM (画像用の FFN) → connector
             枠の中のトークンだけを GCA の key/value にする (枠の外は MiniLM の中で文脈として使う)
      見比べる: MiniLM の出力 → img_distill (DINOv3 の最終層をまねる蒸留の出口) → target の最終層と match_maps → ヘッドの直前に足す
見本を通すのは MiniLM だけ。DINOv3 に見本を通すのは、学習中に蒸留のお手本を作るとき (teacher) だけ。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import OmniPromptPilot, box_to_patch_mask


def match_maps(T, R, inside, k: int = 5):
    """T (B, N, d)・R (B, M, d) は正規化済み、inside (B, M) bool → (B, N, 3) = (s_in, s_out, r)。学習する重みはない。
      s_in  = 枠の中のマスとの最大の cos 類似度
      s_out = 枠の外のマスとの最大の cos 類似度
      r     = 近い枠の外のマスからのずれの向きが、枠の中のマスのずれの向きとどれだけ同じか
    枠の外のマスが k 個ない見本では s_out と r を 0 にする。"""
    T, R = T.float(), R.float()
    ok = ((~inside).sum(1) >= k)[:, None]
    sim = T @ R.transpose(1, 2)
    s_in = sim.masked_fill(~inside[:, None], -1).amax(-1)
    out = sim.masked_fill(inside[:, None], -2)

    def resid(x, s):                                               # 近い枠の外のマス k 個の平均からのずれの向き
        j = s.topk(k, -1).indices                                  # (B, N, k)
        w = torch.zeros_like(s).scatter_(-1, j, 1.0 / k)
        return F.normalize(x - w @ R, dim=-1)
    rt = resid(T, out)
    rr = resid(R, (R @ R.transpose(1, 2)).masked_fill(inside[:, None], -2))
    r = (rt @ rr.transpose(1, 2)).masked_fill(~inside[:, None], -1).amax(-1)
    return torch.stack([s_in, out.amax(-1) * ok, r * ok], -1)


class OmniMatchPilot(OmniPromptPilot):
    """MiniPilot-Omni の画像プロンプトに「見比べる」を足したもの。GCA・connector・ヘッドはテキスト用を凍結したまま共用する。
    学習するもの: 画像の入口、画像用の FFN、img_distill、見比べた結果を特徴に足す MLP (m_last、出口は 0 で初期化)。
    テキストと音声の経路は変わらない。"""

    def __init__(self, base, d_hid: int = 128):
        super().__init__(base, ref_size=112, img_stem="conv")      # 16 倍に縮小する入口 (4 段)
        self.ref_size, self.grid = 224, 14
        self.img_row, self.img_col = (nn.Parameter(torch.randn(self.grid, self.d) * 0.02) for _ in range(2))
        d = base.vision_model.trunk.embed_dim
        self.m_last = nn.Sequential(nn.Linear(6, d_hid), nn.GELU(), nn.Linear(d_hid, d))
        nn.init.zeros_(self.m_last[-1].weight), nn.init.zeros_(self.m_last[-1].bias)
        for n, p in self.named_parameters():                       # 音声の部品は学習しない
            if n.startswith("aud_") or ".experts.audio." in n:
                p.requires_grad_(False)

    def lm(self, ref, box):
        """見本 (B, 3, 224, 224) と枠 → MiniLM の出力。[CLS] [IMG] 14×14 [/IMG] [SEP] の順。"""
        return OmniPromptPilot.encode(self, *self.embed_image(ref, box), "image")

    def encode(self, ref, box):
        """見本 (枠の 2 倍の範囲の切り出し) と切り出しの中の枠 (相対 xyxy) → プロンプト (使い回せる)。最後は MiniLM の出力 (補助の損失用)。"""
        h = self.lm(ref, box)
        last = F.normalize(self.img_distill(h[:, 2:-2]).float(), dim=-1)
        inside = box_to_patch_mask(box.float(), self.grid).flatten(1)
        two = inside.new_ones(len(inside), 2)
        return self.base.connector(h), ~torch.cat([two, inside, two], 1), last, inside, h

    def heat(self, images, prompt):
        """→ ロジット (B, g²)。"""
        kv, pad, last, inside = prompt[:4]
        vm = self.base.vision_model
        f = vm(images, kv, attn_mask=pad, gcas=None)[:, vm.trunk.num_prefix_tokens:]
        with torch.autocast("cuda", enabled=False):
            m = match_maps(F.normalize(f.float(), dim=-1), last, inside)
        m = self.m_last(torch.cat([m, m - m.amax(1, keepdim=True)], -1))    # 画像の中で一番高いマスとの差も渡す
        return self.base.lin_seg_head(f + m.to(f.dtype)).squeeze(-1)

    def forward(self, images, ref, box):
        return self.heat(images, self.encode(ref, box))

    forward_image = forward

    def forward_audio(self, images, mel, mel_len):
        """音声プロンプト (元の omni と同じ経路。見比べる処理は使わない)。重みは tools/merge_omni.py でまとめたもの。"""
        emb, mask = self.embed_audio(mel, mel_len)
        return OmniPromptPilot.heat(self, images, OmniPromptPilot.encode(self, emb, mask, "audio"), mask)

    @torch.no_grad()
    def teacher(self, ref):
        """蒸留のお手本 (学習中だけ): 見本を DINOv3 に通した最終層のパッチ特徴 (正規化)。"""
        vm = self.base.vision_model
        return F.normalize(vm(ref, None, gcas=nn.ModuleDict())[:, vm.trunk.num_prefix_tokens:].float(), dim=-1)

    def aux(self, prompt, text, has_text, ref):
        """補助の損失 → (名前の文埋め込みとの 1 − cos、蒸留)。蒸留 = お手本との 1 − cos + 画像の平均を引いた特徴どうしの 1 − cos
        (後の方は、マスごとの違い = 欠陥と周りの違いもまねさせるため)。"""
        _, pad, s, _, h = prompt
        n, t = len(text), self.teacher(ref)
        a = 1 - (self.pool(h[:n].float(), (~pad[:n]).long()) * text).sum(-1)
        c = lambda q: q - q.mean(1, keepdim=True)  # noqa: E731
        d = (1 - F.cosine_similarity(self.img_distill(h[:n, 2:-2]).float(), t, dim=-1)).mean() + (1 - F.cosine_similarity(c(s[:n]), c(t), dim=-1)).mean()
        return (a * has_text).sum() / has_text.sum().clamp(min=1), d


def load_image_prompt(ckpt: str, device="cuda"):
    """学習済みの best_model.pth → 評価用のモデル。"""
    from test import load_tiny
    ck = torch.load(ckpt, map_location=device, weights_only=True)
    m = OmniMatchPilot(load_tiny(ck["args"]["base_ckpt"])).to(device)
    r = m.load_state_dict(ck["state"], strict=False)
    assert not r.unexpected_keys and all(k.startswith("base.") for k in r.missing_keys), r
    if "mel" in ck:                                                # 音声もまとめた重み (tools/merge_omni.py)
        m.mel_mean, m.mel_std = ck["mel"]["mean"], ck["mel"]["std"]
    print(ckpt, "step", ck["step"])
    return m.eval()
