"""
vis_teacher_inputs.py - 損失の図 (tools/vis_loss_diagram.py) と同じ例の、入力画像と教師を 1 枚ずつ保存する (タイトルなし)

例: COCO val の target (既定 2943、飛行機)。<out-dir>/ に保存する:
  input_original.png       元の入力画像 (元の解像度)
  input_224.png            モデルに入る 224px の画像
  teacher_mask.png         そのカテゴリの全インスタンスのマスク (COCO のアノテーション) を元画像に重ねたもの
  teacher_steervit.png     SteerViT (カテゴリ名のテキスト) のヒートマップ (24×24) を 224px の画像に重ねたもの
  teacher_steervit_raw.png 同じヒートマップだけ (24×24 のパッチ)
  teacher_steervit_14.png  マージ前の SteerViT (14×14 に縮めて正規化)
  teacher_mask_cov.png     マージ前のマスク (各パッチがマスクに覆われる割合、14×14)
  teacher_steervit_x_mask.png  元の MiniPilot の教師 = normalize(SteerViT (14×14) × (被覆率 + 0.1)) (14×14)
  minipilot_heatmap.png    MiniPilot (カテゴリ名のテキスト) のヒートマップ (14×14) を 224px の画像に重ねたもの
  minipilot_heatmap_raw.png  同じヒートマップだけ (14×14 のパッチ)
  audio_waveform.png / audio_logmel.png   音声プロンプトの入力 (FSD50K --clip) の波形と log-mel
  audio_ap_heatmap(_raw).png    既存 AP (mn10 トークン) のヒートマップ
  audio_omni_heatmap(_raw).png  Omni の音声 (--omni-audio-ckpt) のヒートマップ
GPU を使わず CPU で動く。

使い方:
  /home/kato/anaconda3/envs/tinysteer/bin/python tools/vis_teacher_inputs.py
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # CPU で動かす (torch より先に)

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from model import STEERVIT_IMG_SIZE  # noqa: E402
from train_vp import VPCache, VPDataset  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def save_img(path: str, im: np.ndarray, overlay: np.ndarray | None = None, cmap="jet", alpha=0.5,
             grid: int = 0, vmax=None):
    h, w = im.shape[:2]
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(im, interpolation="bilinear")
    if overlay is not None:
        ax.imshow(overlay, cmap=cmap, alpha=alpha, extent=(-0.5, w - 0.5, h - 0.5, -0.5),
                  interpolation="nearest", vmin=0, vmax=vmax if vmax is not None else overlay.max())
    for k in range(1, grid):
        ax.axhline(k * h / grid - 0.5, color="white", lw=0.4, alpha=0.6)
        ax.axvline(k * w / grid - 0.5, color="white", lw=0.4, alpha=0.6)
    ax.axis("off")
    fig.savefig(path, dpi=150 if max(h, w) <= 336 else 100)
    plt.close(fig)
    print(f"saved {path}")


def save_patches(path: str, v: np.ndarray, g: int, cmap="magma"):
    fig = plt.figure(figsize=(3, 3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(v.reshape(g, g), cmap=cmap, vmin=0, vmax=v.max(), interpolation="nearest")
    for k in range(1, g):
        ax.axhline(k - 0.5, color="white", lw=0.3, alpha=0.5)
        ax.axvline(k - 0.5, color="white", lw=0.3, alpha=0.5)
    ax.axis("off")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vp-cache", default="/data2/kato/dataset/vp_cache_coco")
    p.add_argument("--img-cache", default="/data2/kato/dataset/img_cache_224")
    p.add_argument("--steervit-ckpt", default="./pretrained_weights/steervit_dinov2_base (1).pth")
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--ap-cache", default="/data2/kato/dataset/ap_cache_fsd50k")
    p.add_argument("--ap-ckpt", default="./result/ckpts_ap_mn10_crop_presence/best_model.pth")
    p.add_argument("--omni-audio-ckpt", default="./result/ckpts_omni_ao_gen/best_audio.pth")
    p.add_argument("--clip", default="23519", help="音声プロンプトの FSD50K クリップ (vis_loss_diagram.py と同じ)")
    p.add_argument("--target", type=int, default=2943)
    p.add_argument("--mask-eps", type=float, default=0.1)
    p.add_argument("--out-dir", default="./docs/images/omni_losses")
    args = p.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(args.out_dir, exist_ok=True)
    out = lambda n: os.path.join(args.out_dir, n)  # noqa: E731

    D.set_image_cache(args.img_cache)
    vc = VPCache(args.vp_cache, "val")
    vds = VPDataset(vc, fixed_ref=True, seed=0, ref_mode="crop", ref_size=112)
    img, _, _, dist, _ = vds[args.target]
    name = vc.cat_names[int(vc.t_cat[args.target])]
    path = vc.paths[args.target]
    t = np.load(os.path.join(args.vp_cache, "val", "targets.npz"))
    image_id, cat_id = int(t["image_id"][args.target]), int(t["cat_id"][args.target])
    print(f"target {args.target}: {name}  image_id={image_id} cat_id={cat_id}  {path}")

    # 元の入力画像と 224px の画像
    orig = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255
    save_img(out("input_original.png"), orig)
    im224 = np.clip(img.permute(1, 2, 0).numpy() * STD + MEAN, 0, 1)
    save_img(out("input_224.png"), im224)

    # マスク (COCO のアノテーション、そのカテゴリの全インスタンスの和集合)
    from pycocotools.coco import COCO
    ann = os.path.join(os.path.dirname(os.path.dirname(path)), "annotations", "instances_val2017.json")
    coco = COCO(ann)
    H, W = orig.shape[:2]
    m = np.zeros((H, W), dtype=np.uint8)
    for a in coco.loadAnns(coco.getAnnIds(imgIds=[image_id], catIds=[cat_id], iscrowd=None)):
        m |= coco.annToMask(a)
    over = orig.copy()
    over[m > 0] = 0.45 * over[m > 0] + 0.55 * np.array([1.0, 0.15, 0.15])
    save_img(out("teacher_mask.png"), over)

    # SteerViT (カテゴリ名のテキスト)
    from steervit.model import SteerViT
    sv = SteerViT.from_pretrained(args.steervit_ckpt, device="cpu")
    sv.eval()
    npre = sv.vision_model.trunk.num_prefix_tokens if hasattr(sv.vision_model, "trunk") else 1
    x = F.interpolate(img[None], size=(STEERVIT_IMG_SIZE, STEERVIT_IMG_SIZE), mode="bicubic", align_corners=False)
    f = sv.forward(x, [name])
    soft = F.softmax(sv.lin_seg_head(f[:, npre:]).squeeze(-1).float(), -1)[0]
    tg = int(round(soft.numel() ** 0.5))
    save_img(out("teacher_steervit.png"), im224, soft.reshape(tg, tg).numpy(), alpha=0.5)
    save_patches(out("teacher_steervit_raw.png"), soft.numpy(), tg)
    # 元の MiniPilot の教師: 14×14 に縮めて、マスクの被覆率 (+ eps) を掛けて正規化
    g = 14
    s14 = F.interpolate(soft.reshape(1, 1, tg, tg), size=(g, g), mode="bilinear", align_corners=False).reshape(-1)
    s14 = s14 / s14.sum()
    cov = torch.from_numpy(np.asarray(vc.cov[args.target], dtype=np.float32)) if hasattr(vc, "cov") else None
    if cov is None:
        cov = torch.from_numpy(np.asarray(dist, dtype=np.float32))
        cov = cov / cov.max()
    # マージする前の 2 つ (同じ 14×14 のパッチで): SteerViT を縮めたもの、マスクの被覆率
    save_patches(out("teacher_steervit_14.png"), s14.numpy(), g)
    save_patches(out("teacher_mask_cov.png"), cov.numpy(), g)
    tch = s14 * (cov + args.mask_eps)
    tch = tch / tch.sum()
    save_patches(out("teacher_steervit_x_mask.png"), tch.numpy(), g)

    # MiniPilot (学習済みの生徒、カテゴリ名のテキスト) のヒートマップ
    from test import load_tiny
    base = load_tiny(args.base_ckpt)
    base.eval()
    feats = base(img[None], [name])
    zmp = base.lin_seg_head(feats[:, base.vision_model.trunk.num_prefix_tokens:]).squeeze(-1).float()[0]
    hmp = F.softmax(zmp, -1)
    gm = int(round(hmp.numel() ** 0.5))
    save_img(out("minipilot_heatmap.png"), im224, hmp.reshape(gm, gm).numpy(), alpha=0.5)
    save_patches(out("minipilot_heatmap_raw.png"), hmp.numpy(), gm)

    # ── 音声プロンプト (FSD50K のクリップ --clip): 入力の波形 / log-mel と、既存 AP と Omni の音声のヒートマップ ──
    from model import AudioPromptPilot, OmniPromptPilot
    from train_ap import APCache
    from precompute_mel import load_wav16k
    import precompute_audio as PA
    apc = APCache(args.ap_cache)
    clips = json.load(open(os.path.join(args.ap_cache, "clips.json")))
    jc = next(k for k, c in enumerate(clips) if c["fname"] == args.clip)
    c = clips[jc]
    sub = "FSD50K.eval_audio" if c["split"] == "eval" else "FSD50K.dev_audio"
    wav = load_wav16k(os.path.join(PA.FSD_ROOT, sub, c["fname"] + ".wav"))
    fig = plt.figure(figsize=(6, 1.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.plot(np.arange(len(wav)) / 16000, wav, color="tab:purple", lw=0.4)
    ax.set_xlim(0, len(wav) / 16000)
    ax.axis("off")
    fig.savefig(out("audio_waveform.png"), dpi=150)
    plt.close(fig)
    print(f"saved {out('audio_waveform.png')}  ({c['fname']}, {len(wav) / 16000:.1f} 秒)")
    mm = json.load(open(os.path.join(args.ap_cache, "mel_meta.json")))
    mel_all = np.memmap(os.path.join(args.ap_cache, "mel.dat"), dtype="float16", mode="r",
                        shape=(len(clips), mm["max_frames"], mm["n_mels"]))
    ml = int(np.load(os.path.join(args.ap_cache, "mel_len.npy"))[jc])
    fig = plt.figure(figsize=(6, 1.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.asarray(mel_all[jc, :ml], dtype=np.float32).T, origin="lower", aspect="auto", cmap="magma")
    ax.axis("off")
    fig.savefig(out("audio_logmel.png"), dpi=150)
    plt.close(fig)
    print(f"saved {out('audio_logmel.png')}")

    ack = torch.load(args.ap_ckpt, map_location="cpu", weights_only=True)
    ap = AudioPromptPilot(base, d_audio=apc.meta["d_tok"], n_null=ack["args"]["n_null"])
    ap.load_state_dict(ack["ap_state"], strict=False)
    ap.eval()
    K = int(apc.tok_len[jc])
    tok = torch.from_numpy(np.asarray(apc.tok[jc], dtype=np.float32))[None]
    hap = F.softmax(ap(img[None], tok, torch.tensor([K])).float()[0], -1)
    save_img(out("audio_ap_heatmap.png"), im224, hap.reshape(gm, gm).numpy(), alpha=0.5)
    save_patches(out("audio_ap_heatmap_raw.png"), hap.numpy(), gm)

    ock = torch.load(args.omni_audio_ckpt, map_location="cpu", weights_only=True)
    oa, st = ock["args"], ock["omni_state"]
    om = OmniPromptPilot(base, ref_size=oa["ref_size"], n_mels=mm["n_mels"], audio_ch=oa["audio_ch"],
                         mel_mean=mm["mean"], mel_std=mm["std"], img_stem=oa.get("img_stem", "patch"),
                         lora_rank=oa.get("lora_rank", 0), img_gca=oa.get("img_gca", False),
                         aud_gca=any(k.startswith("aud_gca.") for k in st))
    om.load_state_dict(st, strict=False)
    om.eval()
    mel = torch.from_numpy(np.asarray(mel_all[jc], dtype=np.float32))[None]
    hom = F.softmax(om.forward_audio(img[None], mel, torch.tensor([ml])).float()[0], -1)
    save_img(out("audio_omni_heatmap.png"), im224, hom.reshape(gm, gm).numpy(), alpha=0.5)
    save_patches(out("audio_omni_heatmap_raw.png"), hom.numpy(), gm)


if __name__ == "__main__":
    main()
