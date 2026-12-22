"""
vis_omni.py - OmniPromptPilot (MiniLM に生の画像パッチ / log-mel を入れる) と既存の VP / AP のヒートマップを並べる

列 = Text (MiniPilot) | Visual prompt: 既存 VP | Visual prompt: Omni | Audio prompt: 既存 AP | Audio prompt: Omni。
行 = 画像 (vp_cache_coco/val の target 番号、既定は README の図と同じ 4 枚)。上段にプロンプト。
プロンプト (参照の切り出しと音声クリップ) は vis_teaser.py と同じ選び方 (既存の text / VP / AP で一番よく当たる組) で、
Omni にも同じ参照と同じクリップ (log-mel は tools/precompute_mel.py のもの) を入れる。参照は VP には 112px、
Omni には学習時の ref_size で読み直して渡す (vis_teaser.omni_logits)。
色は vis_teaser.py の --scale presence と同じ: (z - 画像の中央値)+ × σ(s)、全パネル共通のスケール。

使い方:
  bash tools/run_gpu0.sh tools/vis_omni.py --out ./analysis/omni/heatmap_airplane.png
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
plt.rcParams["font.family"] = "Noto Sans"
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from model import AudioPromptPilot, presence_score  # noqa: E402
from train_ap import APCache, APDataset  # noqa: E402
from train_vp import DEVICE, VPCache, VPDataset, build_model, patch_masks  # noqa: E402
from vis_teaser import heat_overlay, omni_logits  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--omni-ckpt", default="./result/ckpts_omni_img20_conv224/best_image.pth",
                   help="Omni の画像プロンプトに使うチェックポイント")
    p.add_argument("--omni-audio-ckpt", default="./result/ckpts_omni_ao_gen/best_audio.pth",
                   help="Omni の音声プロンプトに使うチェックポイント (省略時は --omni-ckpt)")
    p.add_argument("--vp-ckpt", default="./result/ckpts_vp_mix_crop112_presence/best_model.pth")
    p.add_argument("--ap-ckpt", default="./result/ckpts_ap_mn10_crop_presence/best_model.pth")
    p.add_argument("--vp-cache", default="/data2/kato/dataset/vp_cache_coco")
    p.add_argument("--ap-cache", default="/data2/kato/dataset/ap_cache_fsd50k")
    p.add_argument("--img-cache", default="/data2/kato/dataset/img_cache_224")
    p.add_argument("--category", default="airplane")
    p.add_argument("--images", default="2943,2395,9538,3484")
    p.add_argument("--out", default="./analysis/omni/heatmap_airplane.png")
    args = p.parse_args()
    images = [int(x) for x in args.images.split(",")]
    args.omni_audio_ckpt = args.omni_audio_ckpt or args.omni_ckpt

    D.set_image_cache(args.img_cache)
    vck = torch.load(args.vp_ckpt, map_location=DEVICE, weights_only=True)
    va = SimpleNamespace(**vck["args"])
    vp = build_model(va)
    vp.load_state_dict(vck["vp_state"], strict=False)
    vp.eval()
    base = vp.base
    npt = base.vision_model.trunk.num_prefix_tokens
    ack = torch.load(args.ap_ckpt, map_location=DEVICE, weights_only=True)
    ac = APCache(args.ap_cache)
    ap = AudioPromptPilot(base, d_audio=ac.meta["d_tok"], n_null=ack["args"]["n_null"]).to(DEVICE)
    ap.load_state_dict(ack["ap_state"], strict=False)
    ap.eval()
    mm = json.load(open(os.path.join(args.ap_cache, "mel_meta.json")))
    mel_dat = np.memmap(os.path.join(args.ap_cache, "mel.dat"), dtype="float16", mode="r",
                        shape=(len(ac.clip_cat), mm["max_frames"], mm["n_mels"]))
    mel_len = np.load(os.path.join(args.ap_cache, "mel_len.npy"))

    vc = VPCache(args.vp_cache, "val")
    vds = VPDataset(vc, fixed_ref=True, seed=0, ref_mode=va.ref_mode, ref_size=va.ref_size)
    ads = APDataset(ac, "val", "eval", seed=0)
    src0 = list(ac.meta["sources"]).index("coco")
    over, cent = patch_masks(vc.boxes, vc.box_off, vc.grid)
    name = args.category

    def logits(ti, ref, box, tok, n):
        """既存モデル (text / VP / AP) のロジット。"""
        img = vds[ti][0][None].to(DEVICE)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lt = base.lin_seg_head(base(img, [name])[:, npt:]).squeeze(-1)
            lv = vp(img, ref[None].to(DEVICE), box[None].to(DEVICE))
            la = ap(img, tok[None].to(DEVICE), torch.tensor([n], device=DEVICE))
        return [x.float()[0].cpu() for x in (lt, lv, la)]

    # プロンプト: vis_teaser.py と同じ (既存の text / VP / AP で一番よく当たる target の参照とクリップ)
    best = None
    for r in np.flatnonzero((ads.cat == ac.names.index(name)) & (ads.src == src0)):
        ti = int(ads.idx[r])
        _, ref, box, _, _ = vds[ti]
        _, tok, n, _, _ = ads[r]
        hs = [z.softmax(-1).numpy() for z in logits(ti, ref, box, tok, n)]
        if not all(cent[ti][h.argmax()] for h in hs):
            continue
        bx = vc.boxes[vc.box_off[ti]:vc.box_off[ti + 1]]
        if not 0.05 <= float(sum((b[2] - b[0]) * (b[3] - b[1]) for b in bx)) <= 0.5:
            continue
        s = min(float((h * over[ti]).sum()) for h in hs)
        if best is None or s > best[0]:
            best = (s, ti, int(r), ref, box, tok, n)
    _, ti0, r0, ref, box, tok, n = best
    j_ref, j_clip = vds.ref_index(ti0), int(ads.fixed_clip[r0])
    clip = json.load(open(os.path.join(args.ap_cache, "clips.json")))[j_clip]
    print(f"prompt: reference {j_ref} (from target {ti0})  clip {clip['fname']}", flush=True)

    heats = []
    old = [logits(ti, ref, box, tok, n) for ti in images]
    omni = omni_logits(args, base, vc, vds, va.ref_mode, ti0, j_clip, images, len(ac.clip_cat))
    for ti, (lt, lv, la), (lo, lao) in zip(images, old, omni):
        lg = [lt, lv, torch.from_numpy(lo), la, torch.from_numpy(lao)]
        row = []
        for z in lg:
            s = float(torch.sigmoid(presence_score(z[None], base.presence_topk))[0])
            zz = z.numpy()
            row.append((np.clip(zz - np.median(zz), 0, None) * s, s))
        heats.append(row)
        print(f"  ti={ti} ({vc.cat_names[int(vc.t_cat[ti])]})  σ(s) text/VP/Omni-img/AP/Omni-aud = "
              + " / ".join(f"{s:.2f}" for _, s in row), flush=True)
    vmax = max(float(h.max()) for row in heats for h, _ in row)

    from PIL import Image
    ref_img = Image.open(os.path.join(vds.crop_dir, str(j_ref // 1000), f"{j_ref}.jpg")).convert("RGB")
    spec = np.asarray(mel_dat[j_clip, :int(mel_len[j_clip])], dtype=np.float32).T

    titles = ["Text\n(MiniPilot)", "Visual prompt\nVP (DINOv3 feat.)", "Visual prompt\nOmni (raw pixels into MiniLM)",
              "Audio prompt\nAP (mn10 tokens)", "Audio prompt\nOmni (log-mel into MiniLM)"]
    nc, nr = 5, len(images)
    fig, axes = plt.subplots(nr + 1, nc, figsize=(3.3 * nc, 2.6 * nr + 1.9),
                             gridspec_kw={"height_ratios": [0.62] + [1] * nr})
    for c in range(nc):
        ax = axes[0, c]
        ax.axis("off")
        ax.set_title(titles[c], fontsize=12, fontweight="bold")
        if c == 0:
            ax.text(0.5, 0.5, f'"{name}"', ha="center", va="center", fontsize=18, family="Noto Sans Mono",
                    transform=ax.transAxes)
        elif c in (1, 2):
            ax.imshow(ref_img)
        else:
            ax.imshow(spec, origin="lower", cmap="magma", aspect="auto")
    for r, (ti, row) in enumerate(zip(images, heats), 1):
        img = Image.open(vc.paths[ti]).convert("RGB")
        for c, (h, s) in enumerate(row):
            ax = axes[r, c]
            heat_overlay(ax, img, h, vc.grid, vmax)
            ax.text(0.02, 0.04, f"σ(s)={s:.2f}", transform=ax.transAxes, fontsize=9, color="white",
                    bbox=dict(facecolor="black", alpha=0.55, pad=1.5, edgecolor="none"))
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"saved {args.out}  vmax={vmax:.3f}")


if __name__ == "__main__":
    main()
