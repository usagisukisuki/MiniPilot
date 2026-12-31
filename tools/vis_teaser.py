"""
vis_teaser.py - README 冒頭の図: 1 組のプロンプト (既定 airplane) を、その物体が写っている画像と写っていない画像に入れる

既定 (--map heatmap) は出力のヒートマップ。--map attention なら 4 列とも attention map (最終ブロックで CLS が各パッチに向ける
attention のヘッド平均、画像ごとに最大値で正規化) にする。

列 (横並び) = DINOv3 attention (プロンプトなし: 凍結 DINOv3 の最終ブロックで CLS が各パッチに向ける attention の
ヘッド平均) | text (カテゴリ名) | visual prompt (参照の切り出し) | audio prompt (FSD50K eval クリップ)。
text / visual / audio の列は MiniPilot-Omni (--merged-ckpt) の出力。--merged-ckpt "" なら改良前の Omni (--omni-ckpt の画像用と
--omni-audio-ckpt の音声用)、さらに --omni-ckpt "" なら専用モデル (VP / AP) の出力にする。
上段に各列のプロンプト、その下に 4 枚の画像 (COCO val2017) を 2×2 で並べる。4 枚すべてに同じプロンプトを使う。

プロンプト: 参照と音声クリップは、そのカテゴリの val target のうち評価の固定の組で一番よく当たるもの
(text / VP / AP の argmax がすべて GT bbox に入り、3 つの AHP の最小値が最大) に固定していた組。Omni を描くときも
  選ぶのは VP / AP で、Omni に都合の良いプロンプトは選ばない。
画像: --images (VP キャッシュ vp_cache_coco/val の target 番号)。既定は飛行機あり 2 枚 (飛行機だけ / 手前にジープとバイク、奥に飛行機)、
飛行機なし 2 枚 (列車 / 猫)。
色: DINOv3 は画像ごとに最大値で正規化。プロンプトの 3 列は全パネル共通のスケール (上限 = 3 列の全パネルの最大値)。
  --scale presence (既定): (z - 画像の中央値)+ × σ(s)。presence を学習した MiniPilot は写っている画像でロジット全体が
    底上げされるので、底上げ分を引いて形を見せ、強さは写っている確率 σ(s) で決める (写っていない画像はほぼ消える)
  --scale logit: ロジットそのもの (0 以下 = 色なし)
画像は 4:3 に中央で切り出す。

使い方:
  bash tools/run_gpu0.sh tools/vis_teaser.py --prompt 4192 --out assets/heatmap_examples.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["font.family"] = "Noto Sans"  # README の図はすべて Noto Sans (等幅は Noto Sans Mono)
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
import precompute_audio as PA  # noqa: E402
from image_prompt import load_image_prompt  # noqa: E402
from model import (AudioPromptPilot, OmniPromptPilot, _patch_sa_capture, _unpatch_sa_capture,  # noqa: E402
                   presence_score, sa_cls_dist)
from train_ap import APCache, APDataset  # noqa: E402
from train_vp import DEVICE, VPCache, VPDataset, build_model, patch_masks  # noqa: E402

ASPECT = 4 / 3   # 画像の幅 / 高さ
PROMPT_H = 0.36  # 上段 (プロンプト) の高さ / 1 列 (2 パネル) の幅


def crop_box(W: int, H: int) -> tuple[int, int, int, int]:
    """画像を ASPECT に中央で切り出す (x0, y0, x1, y1)。"""
    if W / H > ASPECT:
        w = round(H * ASPECT)
        x0 = (W - w) // 2
        return x0, 0, x0 + w, H
    h = round(W / ASPECT)
    y0 = (H - h) // 2
    return 0, y0, W, y0 + h


def heat_overlay(ax, img: Image.Image, heat: np.ndarray, grid: int, vmax: float | None):
    """vmax = None なら画像ごとに最大値で正規化、数値なら 0〜vmax の絶対スケール。"""
    W, H = img.size
    h = torch.from_numpy(heat).view(1, 1, grid, grid).float()
    h = F.interpolate(h, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
    x0, y0, x1, y1 = crop_box(W, H)
    h = h[y0:y1, x0:x1]
    ax.imshow(img.crop((x0, y0, x1, y1)))
    v = h / max(h.max(), 1e-8) if vmax is None else np.clip(h / vmax, 0, 1)
    ax.imshow(v, cmap="jet", vmin=0, vmax=1, alpha=0.5, extent=(0, x1 - x0, y1 - y0, 0))
    ax.set_xlim(0, x1 - x0)
    ax.set_ylim(y1 - y0, 0)
    ax.axis("off")


def omni_logits(args, base, vc, vds, ref_mode, ti0, j_clip, images, n_clips):
    """OmniPromptPilot の (visual, audio) のロジットを画像ごとに返す。プロンプトは target ti0 の参照とクリップ j_clip。"""
    ick = torch.load(args.omni_ckpt, map_location=DEVICE, weights_only=True)
    ack = torch.load(args.omni_audio_ckpt, map_location=DEVICE, weights_only=True)
    oa, st_aud = ick["args"], ack["omni_state"]
    mm = json.load(open(os.path.join(args.ap_cache, "mel_meta.json")))
    om = OmniPromptPilot(base, ref_size=oa["ref_size"], n_mels=mm["n_mels"], audio_ch=oa["audio_ch"],
                         mel_mean=mm["mean"], mel_std=mm["std"], img_stem=oa.get("img_stem", "patch"),
                         lora_rank=oa.get("lora_rank", 0), img_gca=oa.get("img_gca", False),
                         aud_gca=any(k.startswith("aud_gca.") for k in st_aud)).to(DEVICE)

    def load(st, skip):
        """skip = もう一方のモダリティだけが使う重みの接頭辞 (無くてもよい)。"""
        miss = om.load_state_dict(st, strict=False).missing_keys
        bad = [k for k in miss if (not k.startswith("base.") or ".experts." in k)
               and "_distill." not in k and not k.startswith(skip)]
        assert not bad, f"チェックポイントに無い重み: {bad[:5]}"
        om.eval()

    # 参照は Omni の学習と同じ大きさ (ref_size) で読む。選ばれる参照は vds と同じ
    ods = VPDataset(vc, fixed_ref=True, seed=0, ref_mode=ref_mode, ref_size=oa["ref_size"])
    assert ods.ref_index(ti0) == vds.ref_index(ti0)
    _, ref, box, _, _ = ods[ti0]
    ref, box = ref[None].to(DEVICE), box[None].to(DEVICE)
    mel = np.memmap(os.path.join(args.ap_cache, "mel.dat"), dtype="float16", mode="r",
                    shape=(n_clips, mm["max_frames"], mm["n_mels"]))[j_clip]
    mel = torch.from_numpy(np.asarray(mel, dtype=np.float32))[None].to(DEVICE)
    m = torch.tensor([int(np.load(os.path.join(args.ap_cache, "mel_len.npy"))[j_clip])], device=DEVICE)
    imgs = torch.stack([ods[ti][0] for ti in images]).to(DEVICE)
    b = len(images)
    # 重みを入れ替えるので autocast は分ける (autocast は変換した重みを抜けるまでキャッシュする)
    load(ick["omni_state"], "aud_gca.")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lv = om.forward_image(imgs, ref.expand(b, -1, -1, -1), box.expand(b, -1))
    # 音声の経路は画像の入口 (img_*) を使わず、構成 (形) が違うこともあるので読まない
    load({k: v for k, v in st_aud.items() if not k.startswith("img_")}, "img_")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        la = om.forward_audio(imgs, mel.expand(b, -1, -1), m.expand(b))
    return list(zip(lv.float().cpu().numpy(), la.float().cpu().numpy()))


def omni_maps(args, vc, ref_mode, ti0, j_clip, images, n_clips, name):
    """1 つにまとめた MiniPilot-Omni の (text, visual, audio) の attention map とロジットを画像ごとに返す。
    attention は左端の列と同じく、最終ブロックで CLS が各パッチに向ける attention のヘッド平均 (プロンプトは GCA で入る)。"""
    om = load_image_prompt(args.merged_ckpt, DEVICE)
    ods = VPDataset(vc, fixed_ref=True, seed=0, ref_mode=ref_mode, ref_size=om.ref_size)
    _, ref, box, _, _ = ods[ti0]
    mm = json.load(open(os.path.join(args.ap_cache, "mel_meta.json")))
    mel = np.memmap(os.path.join(args.ap_cache, "mel.dat"), dtype="float16", mode="r",
                    shape=(n_clips, mm["max_frames"], mm["n_mels"]))[j_clip]
    mel = torch.from_numpy(np.asarray(mel, dtype=np.float32))[None].to(DEVICE)
    m = torch.tensor([int(np.load(os.path.join(args.ap_cache, "mel_len.npy"))[j_clip])], device=DEVICE)
    imgs = torch.stack([ods[ti][0] for ti in images]).to(DEVICE)
    b, trunk = len(images), om.base.vision_model.trunk
    ref, box = ref[None].to(DEVICE).expand(b, -1, -1, -1), box[None].to(DEVICE).expand(b, -1)
    out, lgs = [], []
    for fn in (lambda: om.base.lin_seg_head(om.base(imgs, [name] * b)[:, trunk.num_prefix_tokens:]).squeeze(-1),
               lambda: om(imgs, ref, box),
               lambda: om.forward_audio(imgs, mel.expand(b, -1, -1), m.expand(b))):
        att = trunk.blocks[-1].attn
        _patch_sa_capture(att)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lgs.append(fn().float().cpu().numpy())
        out.append(sa_cls_dist(_unpatch_sa_capture(att), trunk.num_prefix_tokens).float().cpu().numpy())
    return list(zip(*out)), list(zip(*lgs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vp-ckpt", default="./result/ckpts_vp_mix_crop112_presence/best_model.pth")
    p.add_argument("--ap-ckpt", default="./result/ckpts_ap_mn10_crop_presence/best_model.pth")
    p.add_argument("--omni-ckpt", default="./result/ckpts_omni_img20_conv224/best_image.pth",
                   help='visual prompt の列に使う Omni のチェックポイント ("" なら VP / AP を描く)')
    p.add_argument("--omni-audio-ckpt", default="./result/ckpts_omni_ao_gen/best_audio.pth",
                   help="audio prompt の列に使う Omni のチェックポイント")
    p.add_argument("--vp-cache", default="/data2/kato/dataset/vp_cache_coco")
    p.add_argument("--ap-cache", default="/data2/kato/dataset/ap_cache_fsd50k")
    p.add_argument("--img-cache", default="/data2/kato/dataset/img_cache_224")
    p.add_argument("--category", default="airplane", help="プロンプトのカテゴリ (4 枚すべてに使う)")
    p.add_argument("--images", default="2943,2395,9538,3484",
                   help="2×2 に並べる画像 (vp_cache_coco/val の target 番号、カンマ区切り 4 つ)")
    p.add_argument("--prompt", type=int, default=None,
                   help="プロンプトの組の番号 (実行すると表示される)。指定すると選び直さないので速い")
    p.add_argument("--map", default="heatmap", choices=["heatmap", "attention"],
                   help="attention = MiniPilot-Omni の最終ブロックの CLS → パッチの attention (画像ごとに最大値で正規化)。"
                        "heatmap = 出力のヒートマップ (色は --scale)")
    p.add_argument("--merged-ckpt", default="./result/ckpts_minipilot_omni/best_model.pth",
                   help="MiniPilot-Omni (tools/merge_omni.py)。\"\" なら --omni-ckpt / --omni-audio-ckpt の別々の重み (heatmap だけ)")
    p.add_argument("--scale", default="presence", choices=["logit", "presence"],
                   help="プロンプトの 3 列の色。logit = ロジットそのもの (0 以下は色なし)。presence = (z - 画像の中央値)+ "
                        "× σ(s) (s = presence スコア)。presence を学習したモデルは写っている画像でロジット全体が底上げされ、"
                        "logit では背景まで色が付くので、底上げ分を引いて形を見せ、強さは写っている確率で決める")
    p.add_argument("--out", default="./assets/heatmap_examples.png")
    args = p.parse_args()
    assert args.merged_ckpt or args.map == "heatmap", "--map attention には --merged-ckpt が必要"
    images = [int(x) for x in args.images.split(",")]

    D.set_image_cache(args.img_cache)
    vck = torch.load(args.vp_ckpt, map_location=DEVICE, weights_only=True)
    va = SimpleNamespace(**vck["args"])
    vp = build_model(va)
    vp.load_state_dict(vck["vp_state"], strict=False)
    vp.eval()
    base = vp.base
    vm = base.vision_model
    npt = vm.trunk.num_prefix_tokens
    ack = torch.load(args.ap_ckpt, map_location=DEVICE, weights_only=True)
    ac = APCache(args.ap_cache)
    ap = AudioPromptPilot(base, d_audio=ac.meta["d_tok"], n_null=ack["args"]["n_null"]).to(DEVICE)
    ap.load_state_dict(ack["ap_state"], strict=False)
    ap.eval()

    vc = VPCache(args.vp_cache, "val")
    vds = VPDataset(vc, fixed_ref=True, seed=0, ref_mode=va.ref_mode, ref_size=va.ref_size)
    ads = APDataset(ac, "val", "eval", seed=0)
    src0 = list(ac.meta["sources"]).index("coco")
    over, cent = patch_masks(vc.boxes, vc.box_off, vc.grid)
    g = vc.grid
    clips = json.load(open(os.path.join(args.ap_cache, "clips.json")))
    name = args.category

    def run(ti: int, ref, box, tok, n):
        img = vds[ti][0][None].to(DEVICE)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, sa, _ = vm(img, None, return_attn=True, gcas=nn.ModuleDict())
            feats = base(img, [name])
            lt = base.lin_seg_head(feats[:, npt:]).squeeze(-1)
            lv = vp(img, ref[None].to(DEVICE), box[None].to(DEVICE))
            la = ap(img, tok[None].to(DEVICE), torch.tensor([n], device=DEVICE))
        hd = sa_cls_dist(sa[-1], npt)[0].float().cpu().numpy()
        run.logits = [x.float()[0].cpu().numpy() for x in (lt, lv, la)]
        return [hd] + [x.float().softmax(-1)[0].cpu().numpy() for x in (lt, lv, la)]

    # プロンプト: 評価の固定の組で一番よく当たる target の参照とクリップ
    best = None
    for r in np.flatnonzero((ads.cat == ac.names.index(name)) & (ads.src == src0)):
        ti = int(ads.idx[r])
        bx = vc.boxes[vc.box_off[ti]:vc.box_off[ti + 1]]
        if not 0.05 <= float(sum((b[2] - b[0]) * (b[3] - b[1]) for b in bx)) <= 0.5:
            continue
        if args.prompt is not None and int(r) != args.prompt:
            continue
        _, ref, box, _, _ = vds[ti]
        _, tok, n, _, _ = ads[r]
        hs = run(ti, ref, box, tok, n)[1:]
        if not all(cent[ti][h.argmax()] for h in hs):
            continue
        s = min(float((h * over[ti]).sum()) for h in hs)
        if best is None or s > best[0]:
            best = (s, ti, int(r), ref, box, tok, n)
    _, ti0, r0, ref, box, tok, n = best
    j = vds.ref_index(ti0)
    clip = clips[int(ads.fixed_clip[r0])]
    print(f"prompt: reference {j} (from target {ti0})  clip {clip['fname']}  (--prompt {r0})", flush=True)

    heats, logits = [], []
    for ti in images:
        heats.append(run(ti, ref, box, tok, n))
        logits.append(run.logits)
    if args.merged_ckpt:
        attns, logits = omni_maps(args, vc, va.ref_mode, ti0, int(ads.fixed_clip[r0]), images, len(clips), name)
    elif args.omni_ckpt:
        omni = omni_logits(args, base, vc, vds, va.ref_mode, ti0, int(ads.fixed_clip[r0]), images, len(clips))
        logits = [[lg[0], *o] for lg, o in zip(logits, omni)]
    # プロンプトの 3 列はロジット (または底上げを引いて σ(s) を掛けたもの) で色付けし、全パネル共通のスケールにする。
    # softmax だと物体がない画像でも合計 1 なのでどこかに山ができてしまう
    for h, lg in zip(heats, logits):
        if args.scale == "logit":
            h[1:] = lg
        else:
            h[1:] = [np.clip(z - np.median(z), 0, None)
                     * float(torch.sigmoid(presence_score(torch.from_numpy(z)[None], base.presence_topk))[0]) for z in lg]
    vmax = max(float(h[c].max()) for h in heats for c in (1, 2, 3))
    for ti, lg in zip(images, logits):
        print(f"  ti={ti} ({vc.cat_names[int(vc.t_cat[ti])]})  logit max="
              f"{lg[0].max():.2f}/{lg[1].max():.2f}/{lg[2].max():.2f}  logit mean="
              f"{lg[0].mean():.2f}/{lg[1].mean():.2f}/{lg[2].mean():.2f}  σ(s)="
              + "/".join(f"{float(torch.sigmoid(presence_score(torch.from_numpy(z)[None], base.presence_topk))[0]):.2f}"
                         for z in lg), flush=True)

    if args.map == "attention":
        vmax = None
        for h, a in zip(heats, attns):
            h[1:] = a

    ref_img = Image.open(os.path.join(vds.crop_dir, str(j // 1000), f"{j}.jpg")).convert("RGB")
    wav = PA._load_wav(os.path.join(PA.FSD_ROOT, "FSD50K.eval_audio", clip["fname"] + ".wav"))
    spec = PA.MelEval(DEVICE)(torch.from_numpy(wav)[None].to(DEVICE))[0].cpu().numpy()

    # 4 列 (プロンプトの種類) × [プロンプト / 画像 2×2]。2×2 の画像部分の高さ = 列の幅 / ASPECT
    col_w = 3.6
    fig_h = col_w * (PROMPT_H + 1 / ASPECT) * 1.04 + 0.45
    fig = plt.figure(figsize=(4 * col_w + 0.5, fig_h))
    outer = GridSpec(2, 4, figure=fig, height_ratios=[PROMPT_H, 1 / ASPECT], left=0.004, right=0.996,
                     top=1 - 0.42 / fig_h, bottom=0.004, wspace=0.04, hspace=0.04)
    titles = ["DINOv3 attention", "Text", "Visual", "Audio"]
    for c in range(4):
        top = fig.add_subplot(outer[0, c])
        top.axis("off")
        if c == 0:
            top.text(0.5, PROMPT_H / 2, "(no prompt)", ha="center", va="center", fontsize=15,
                     color="0.45", style="italic")
        elif c == 1:
            top.text(0.5, PROMPT_H / 2, f'"{name}"', ha="center", va="center", fontsize=22,
                     family="Noto Sans Mono")
        elif c == 2:
            rw, rh = ref_img.size
            h = PROMPT_H * 0.96
            w = h * rw / rh
            top.imshow(ref_img, extent=(0.5 - w / 2, 0.5 + w / 2, (PROMPT_H - h) / 2, (PROMPT_H + h) / 2))
        else:
            top.imshow(spec, origin="lower", cmap="magma", extent=(0.04, 0.96, 0.01, PROMPT_H - 0.01))
        top.set_aspect("auto")
        top.set_xlim(0, 1)
        top.set_ylim(0, PROMPT_H)
        top.set_title(titles[c], fontsize=17, fontweight="bold", pad=6)
        inner = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1, c], hspace=0.03, wspace=0.03)
        for e, (ti, h) in enumerate(zip(images, heats)):
            heat_overlay(fig.add_subplot(inner[e // 2, e % 2]), Image.open(vc.paths[ti]).convert("RGB"),
                         h[c], g, None if c == 0 else vmax)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=130)
    plt.close(fig)
    print(f"saved {args.out}  vmax={vmax}")


if __name__ == "__main__":
    main()
