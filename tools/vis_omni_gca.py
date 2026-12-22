"""
vis_omni_gca.py - 画像プロンプトの Omni で、画像用の GCA の有り無しを並べる

列 = Text (MiniPilot) | Visual prompt: 既存 VP | Omni (共有の GCA、6 回目) | Omni (画像用の GCA、8 回目)。
行 = 画像 (vp_cache_coco/val の target 番号、vis_omni.py と同じ 4 枚)。上段にプロンプト。
参照の切り出しは vis_omni.py と同じ選び方 (既存の text / VP / AP で一番よく当たる組)。VP には 112px、Omni には
--ref-size (224) にリサイズした同じ切り出しを入れる。色も vis_omni.py と同じ ((z - 中央値)+ × σ(s)、全パネル共通)。

使い方:
  bash tools/run_gpu0.sh tools/vis_omni_gca.py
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
from model import AudioPromptPilot, OmniPromptPilot, presence_score  # noqa: E402
from train_ap import APCache, APDataset  # noqa: E402
from train_vp import DEVICE, VPCache, VPDataset, build_model, patch_masks  # noqa: E402
from vis_teaser import heat_overlay  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-shared", default="./result/ckpts_omni_img20_conv224/best_image.pth",
                   help="共有の GCA (6 回目)")
    p.add_argument("--ckpt-gca", default="./result/ckpts_omni_img20_conv224_gca/best_image.pth",
                   help="画像用の GCA (8 回目)")
    p.add_argument("--vp-ckpt", default="./result/ckpts_vp_mix_crop112_presence/best_model.pth")
    p.add_argument("--ap-ckpt", default="./result/ckpts_ap_mn10_crop_presence/best_model.pth")
    p.add_argument("--vp-cache", default="/data2/kato/dataset/vp_cache_coco")
    p.add_argument("--ap-cache", default="/data2/kato/dataset/ap_cache_fsd50k")
    p.add_argument("--img-cache", default="/data2/kato/dataset/img_cache_224")
    p.add_argument("--category", default="airplane")
    p.add_argument("--images", default="2943,2395,9538,3484")
    p.add_argument("--out", default="./analysis/omni/heatmap_airplane_gca.png")
    args = p.parse_args()
    images = [int(x) for x in args.images.split(",")]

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

    # Omni は 1 つだけ作り (base の MiniLM を書き換えるため)、チェックポイントを入れ替えて使う。
    # 共有の GCA のときは img_gca を外して forward する
    st_sh = torch.load(args.ckpt_shared, map_location=DEVICE, weights_only=True)
    st_gc = torch.load(args.ckpt_gca, map_location=DEVICE, weights_only=True)
    oa = st_gc["args"]
    for k in ("img_stem", "ref_size", "lora_rank"):
        assert (st_sh["args"].get(k) or 0) == (oa.get(k) or 0), (k, st_sh["args"].get(k), oa.get(k))
    mm = json.load(open(os.path.join(args.ap_cache, "mel_meta.json")))
    from test import load_tiny
    om = OmniPromptPilot(load_tiny(oa["base_ckpt"]).to(DEVICE), ref_size=oa["ref_size"], n_mels=mm["n_mels"], audio_ch=oa["audio_ch"],
                         mel_mean=mm["mean"], mel_std=mm["std"], img_stem=oa.get("img_stem", "patch"),
                         lora_rank=oa.get("lora_rank", 0), img_gca=True).to(DEVICE)
    om.eval()
    gca = om.img_gca
    print(f"shared: {args.ckpt_shared} (epoch {st_sh['epoch']})  gca: {args.ckpt_gca} (epoch {st_gc['epoch']})")

    vc = VPCache(args.vp_cache, "val")
    vds = VPDataset(vc, fixed_ref=True, seed=0, ref_mode=va.ref_mode, ref_size=va.ref_size)
    ods = VPDataset(vc, fixed_ref=True, seed=0, ref_mode="crop", ref_size=oa["ref_size"])
    ads = APDataset(ac, "val", "eval", seed=0)
    src0 = list(ac.meta["sources"]).index("coco")
    over, cent = patch_masks(vc.boxes, vc.box_off, vc.grid)
    name = args.category

    def omni(img, ref, box, st, use_gca):
        om.load_state_dict(st["omni_state"], strict=False)
        om.img_gca = gca if use_gca else None
        try:
            return om.forward_image(img, ref, box)
        finally:
            om.img_gca = gca

    def logits(ti, j_ref, tok=None, n=None, select=False):
        img = vds[ti][0][None].to(DEVICE)
        r1, b1 = vds.load_ref(j_ref)
        r2, b2 = ods.load_ref(j_ref)
        r1, b1 = vds.ref_tf(r1)[None].to(DEVICE), b1[None].to(DEVICE)
        r2, b2 = ods.ref_tf(r2)[None].to(DEVICE), b2[None].to(DEVICE)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lt = base.lin_seg_head(base(img, [name])[:, npt:]).squeeze(-1)
            lv = vp(img, r1, b1)
            if select:
                la = ap(img, tok[None].to(DEVICE), torch.tensor([n], device=DEVICE))
                return [x.float()[0].cpu() for x in (lt, lv, la)]
        # チェックポイントを入れ替えるときは autocast を分ける (autocast は bf16 に変換した重みを、外側の autocast を
        # 抜けるまでキャッシュするので、同じ autocast の中で load_state_dict すると前の重みのまま計算される)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            l6 = omni(img, r2, b2, st_sh, False)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            l8 = omni(img, r2, b2, st_gc, True)
        return [x.float()[0].cpu() for x in (lt, lv, l6, l8)]

    # プロンプト: vis_omni.py と同じ選び方
    best = None
    for r in np.flatnonzero((ads.cat == ac.names.index(name)) & (ads.src == src0)):
        ti = int(ads.idx[r])
        _, tok, n, _, _ = ads[r]
        hs = [z.softmax(-1).numpy() for z in logits(ti, vds.ref_index(ti), tok, n, select=True)]
        if not all(cent[ti][h.argmax()] for h in hs):
            continue
        bx = vc.boxes[vc.box_off[ti]:vc.box_off[ti + 1]]
        if not 0.05 <= float(sum((b[2] - b[0]) * (b[3] - b[1]) for b in bx)) <= 0.5:
            continue
        s = min(float((h * over[ti]).sum()) for h in hs)
        if best is None or s > best[0]:
            best = (s, ti)
    j_ref = vds.ref_index(best[1])
    print(f"prompt: reference {j_ref} (from target {best[1]})", flush=True)

    heats = []
    for ti in images:
        row = []
        for z in logits(ti, j_ref):
            s = float(torch.sigmoid(presence_score(z[None], base.presence_topk))[0])
            zz = z.numpy()
            row.append((np.clip(zz - np.median(zz), 0, None) * s, s))
        heats.append(row)
        print(f"  ti={ti} ({vc.cat_names[int(vc.t_cat[ti])]})  σ(s) text/VP/Omni-shared/Omni-GCA = "
              + " / ".join(f"{s:.2f}" for _, s in row), flush=True)
    vmax = max(float(h.max()) for row in heats for h, _ in row)

    from PIL import Image
    ref_img = Image.open(os.path.join(vds.crop_dir, str(j_ref // 1000), f"{j_ref}.jpg")).convert("RGB")
    titles = ["Text\n(MiniPilot)", "Visual prompt\nVP (DINOv3 feat.)", "Visual prompt: Omni\nshared GCA",
              "Visual prompt: Omni\nimage GCA"]
    nc, nr = 4, len(images)
    fig, axes = plt.subplots(nr + 1, nc, figsize=(3.3 * nc, 2.6 * nr + 1.9),
                             gridspec_kw={"height_ratios": [0.62] + [1] * nr})
    for c in range(nc):
        ax = axes[0, c]
        ax.axis("off")
        ax.set_title(titles[c], fontsize=12, fontweight="bold")
        if c == 0:
            ax.text(0.5, 0.5, f'"{name}"', ha="center", va="center", fontsize=18, family="Noto Sans Mono",
                    transform=ax.transAxes)
        else:
            ax.imshow(ref_img)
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
