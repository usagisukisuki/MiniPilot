"""
vis_loss_diagram.py - OmniPromptPilot の損失 (L_heat / L_pres / L_align / L_dist) を実際の例で図にする

例: COCO val の飛行機の画像 (target 2943) に、別の画像の飛行機の切り出し (参照 87) を入れる。ネガは猫の切り出し。
音声は FSD50K の飛行機のクリップ 23519。モデルは --ckpt (既定: 蒸留ありの best_image)。
GPU を使わず CPU で動く (学習中の GPU に触らない)。

使い方:
  /home/kato/anaconda3/envs/tinysteer/bin/python tools/vis_loss_diagram.py --out docs/images/omni_losses.png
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
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["mathtext.fontset"] = "dejavusans"
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from model import OmniPromptPilot, presence_score  # noqa: E402
from train_ap import APCache  # noqa: E402
from train_vp import VPCache, VPDataset  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def unnorm(x: torch.Tensor) -> np.ndarray:
    return np.clip(x.permute(1, 2, 0).numpy() * STD + MEAN, 0, 1)


def grid_lines(ax, n: int, size: float, color="white", lw=0.4, alpha=0.6):
    for k in range(1, n):
        ax.axhline(k * size / n - 0.5 if size == n else k * size / n, color=color, lw=lw, alpha=alpha)
        ax.axvline(k * size / n - 0.5 if size == n else k * size / n, color=color, lw=lw, alpha=alpha)


def show_patches(ax, v: np.ndarray, g: int, title: str, cmap="magma", vmax=None):
    ax.imshow(v.reshape(g, g), cmap=cmap, vmin=0, vmax=vmax if vmax is not None else v.max(), interpolation="nearest")
    for k in range(1, g):
        ax.axhline(k - 0.5, color="white", lw=0.3, alpha=0.5)
        ax.axvline(k - 0.5, color="white", lw=0.3, alpha=0.5)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def show_img(ax, im: np.ndarray, g: int, title: str):
    ax.imshow(im)
    H, W = im.shape[:2]
    for k in range(1, g):
        ax.axhline(k * H / g, color="white", lw=0.4, alpha=0.7)
        ax.axvline(k * W / g, color="white", lw=0.4, alpha=0.7)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def text_panel(ax, lines: list[tuple[str, float]], x=0.0, y0=0.95, dy=0.085):
    ax.axis("off")
    ax._text_panel = True   # パネルごとの保存では飛ばす
    y = y0
    for s, fs in lines:
        ax.text(x, y, s, fontsize=fs, va="top", ha="left", transform=ax.transAxes)
        y -= dy * fs / 11 * (2.0 if "\\sum" in s or "\\frac" in s else 1.0)   # 大きな Σ / 分数の行は高い


def arrow(fig, a, b, text=""):
    """図の座標 a → b に矢印。"""
    fig.patches.append(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=12,
                                       color="0.35", lw=1.2))
    if text:
        fig.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.006, text, fontsize=8, ha="center", color="0.3")


def pca_rgb(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2 つの特徴 (n, d) を、a で求めた共通の PCA 3 成分で RGB にする (L2 正規化してから)。"""
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    mu = a.mean(0)
    _, _, vt = np.linalg.svd(a - mu, full_matrices=False)
    pa, pb = (a - mu) @ vt[:3].T, (b - mu) @ vt[:3].T
    lo, hi = pa.min(0), pa.max(0)
    return np.clip((pa - lo) / (hi - lo), 0, 1), np.clip((pb - lo) / (hi - lo), 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--ckpt", default="./result/ckpts_omni_distill/best_image.pth")
    p.add_argument("--vp-cache", default="/data2/kato/dataset/vp_cache_coco")
    p.add_argument("--ap-cache", default="/data2/kato/dataset/ap_cache_fsd50k")
    p.add_argument("--img-cache", default="/data2/kato/dataset/img_cache_224")
    p.add_argument("--target", type=int, default=2943)
    p.add_argument("--ref", type=int, default=87)
    p.add_argument("--neg-target", type=int, default=3484, help="この target のカテゴリ (猫) の参照をネガにする")
    p.add_argument("--clip", default="23519")
    p.add_argument("--out", default="./docs/images/omni_losses.png")
    args = p.parse_args()
    torch.set_grad_enabled(False)

    from test import load_tiny
    D.set_image_cache(args.img_cache)
    base = load_tiny(args.base_ckpt)
    apc = APCache(args.ap_cache)
    mm = json.load(open(os.path.join(args.ap_cache, "mel_meta.json")))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    om = OmniPromptPilot(base, ref_size=ck["args"]["ref_size"], n_mels=mm["n_mels"], audio_ch=ck["args"]["audio_ch"],
                         mel_mean=mm["mean"], mel_std=mm["std"], d_audio_teacher=apc.meta["d_tok"],
                         img_stem=ck["args"].get("img_stem", "patch"), lora_rank=ck["args"].get("lora_rank", 0), img_gca=ck["args"].get("img_gca", False), aud_gca=ck["args"].get("aud_gca", False))
    om.load_state_dict(ck["omni_state"], strict=False)
    om.eval()
    print(f"ckpt: {args.ckpt} (epoch {ck['epoch']})")

    vc = VPCache(args.vp_cache, "val")
    vds = VPDataset(vc, fixed_ref=True, seed=0, ref_mode="crop", ref_size=ck["args"]["ref_size"])
    img, _, _, dist, _ = vds[args.target]
    name = vc.cat_names[int(vc.t_cat[args.target])]
    neg_name = vc.cat_names[int(vc.t_cat[args.neg_target])]

    def ref_of(j):
        r, b = vds.load_ref(j)
        return vds.ref_tf(r), b

    ref, box = ref_of(args.ref)
    j_neg = vds.ref_index(args.neg_target)
    ref_n, box_n = ref_of(j_neg)
    I = img[None]

    z, e, h, _ = om.forward_image(I, ref[None], box[None], return_emb=True)
    zn, en, _, _ = om.forward_image(I, ref_n[None], box_n[None], return_emb=True)
    z, zn = z[0].float(), zn[0].float()
    s, sn = float(presence_score(z[None])[0]), float(presence_score(zn[None])[0])
    heat = -(dist * F.log_softmax(z, -1)).sum().item()
    t_pos, t_neg = om.text_embedding([name, neg_name])
    cos_pp, cos_pn = float(e[0] @ t_pos), float(e[0] @ t_neg)
    cos_np, cos_nn = float(en[0] @ t_pos), float(en[0] @ t_neg)
    # 画像の蒸留
    vm = base.vision_model
    tgt = vm(ref[None], None, gcas=nn.ModuleDict())[0, vm.trunk.num_prefix_tokens:].float().numpy()
    g_ref = om.grid if ref.shape[-1] == om.ref_size else ref.shape[-1] // 16
    pred = om.img_distill(h[:, 2:2 + len(tgt)])[0].float().numpy()
    cos_img = (pred * tgt).sum(1) / np.linalg.norm(pred, axis=1) / np.linalg.norm(tgt, axis=1)
    rgb_t, rgb_p = pca_rgb(tgt, pred)
    # 音声
    clips = json.load(open(os.path.join(args.ap_cache, "clips.json")))
    jc = next(k for k, c in enumerate(clips) if c["fname"] == args.clip)
    mel_all = np.memmap(os.path.join(args.ap_cache, "mel.dat"), dtype="float16", mode="r",
                        shape=(len(clips), mm["max_frames"], mm["n_mels"]))
    ml = int(np.load(os.path.join(args.ap_cache, "mel_len.npy"))[jc])
    mel = torch.from_numpy(np.asarray(mel_all[jc], dtype=np.float32))[None]
    za, _, ha, ma = om.forward_audio(I, mel, torch.tensor([ml]), return_emb=True)
    sa = float(presence_score(za.float())[0])
    K = int(apc.tok_len[jc])
    g_tok = torch.from_numpy(np.asarray(apc.tok[jc], dtype=np.float32))
    T = ha.shape[1] - 4
    x = ha[0, 2:-2] * ma[0, 2:-2, None]
    seg = torch.arange(T) // 8
    pooled = torch.stack([x[(seg == k) & (ma[0, 2:-2] > 0)].mean(0) for k in range(K)])
    cos_aud = F.cosine_similarity(om.aud_distill(pooled), g_tok[:K], dim=-1).numpy()
    print(f"heat={heat:.3f}  s={s:.2f} σ={1/(1+np.exp(-s)):.2f}  s_neg={sn:.2f}  cos(e,{name})={cos_pp:.3f}  "
          f"cos_img mean={cos_img.mean():.3f}  cos_aud mean={cos_aud.mean():.3f}  audio σ={1/(1+np.exp(-sa)):.2f}")

    sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    im = unnorm(img)
    g = 14
    fig = plt.figure(figsize=(17, 18))
    gs = fig.add_gridspec(4, 5, height_ratios=[1, 1, 0.75, 1.3], hspace=0.42, wspace=0.28,
                          left=0.03, right=0.98, top=0.95, bottom=0.07)
    sup = fig.suptitle("OmniPromptPilot の損失 (1 サンプル、画像プロンプトの例)", fontsize=17, fontweight="bold")

    marks = [("heat", len(fig.axes))]   # (名前, その節の最初の axes の番号)
    # ── 1. L_heat ──
    fig.text(0.03, 0.962 - 0.005, "", fontsize=1)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(unnorm(ref))
    ax.set_title(f"プロンプト u: 参照の切り出し\n(別の画像の {name}、112px)", fontsize=10)
    ax.add_patch(Rectangle((box[0] * 112, box[1] * 112), (box[2] - box[0]) * 112, (box[3] - box[1]) * 112,
                           fill=False, ec="yellow", lw=1.5))
    ax.axis("off")
    show_img(fig.add_subplot(gs[0, 1]), im, g, "対象画像 x (224px)\n16×16 px のパッチ 14×14 = 196 個")
    pm = dist.numpy()
    sm = F.softmax(z, -1).numpy()
    vmax = max(pm.max(), sm.max())
    show_patches(fig.add_subplot(gs[0, 2]), pm, g, "教師分布 p (196 パッチ、和 = 1)\n= 飛行機のマスクが覆う割合を正規化", vmax=vmax)
    show_patches(fig.add_subplot(gs[0, 3]), sm, g, "生徒 softmax(z) (196 パッチ、和 = 1)\nz = パッチごとのロジット", vmax=vmax)
    text_panel(fig.add_subplot(gs[0, 4]), [
        ("① L_heat: ヒートマップの形", 13),
        (r"$\mathcal{L}_{heat} = -\sum_{i=1}^{196} p_i \log \mathrm{softmax}(z)_i$", 12),
        ("パッチごとの分布を教師に合わせる", 10),
        ("(soft な交差エントロピー)", 10),
        (f"この例: {heat:.2f}", 10),
        ("softmax なので z 全体に定数を", 10),
        ("足しても値は変わらない", 10),
        ("→ 高さは ② で決める", 10),
    ])

    marks.append(("pres", len(fig.axes)))
    # ── 2. L_pres ──
    zz = [z.numpy(), zn.numpy()]
    lim = max(abs(v).max() for v in zz)
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(unnorm(ref_n))
    ax.set_title(f"ネガのプロンプト ū:\n写っていない {neg_name} の切り出し", fontsize=10)
    ax.axis("off")
    for c, (v, lab, sv, y) in enumerate(((zz[0], f"ポジ: x + {name} の参照", s, 1),
                                         (zz[1], f"ネガ: 同じ x + {neg_name} の参照", sn, 0)), 1):
        ax = fig.add_subplot(gs[1, c])
        ax.imshow(v.reshape(g, g), cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        ax.set_title(f"{lab}\nロジット z (赤 = 高い)", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"s = log mean exp(z) = {sv:+.2f}\nσ(s) = {sig(sv):.2f}  (正解 y = {y})", fontsize=10)
    ax = fig.add_subplot(gs[1, 3])
    xs = np.linspace(-8, 8, 200)
    ax.plot(xs, sig(xs), color="0.4")
    ax.scatter([s], [sig(s)], color="tab:red", zorder=3, label=f"ポジ s={s:+.1f}")
    ax.scatter([sn], [sig(sn)], color="tab:blue", zorder=3, label=f"ネガ s={sn:+.1f}")
    ax.set_xlabel("s (画像全体のスコア)")
    ax.set_ylabel("σ(s) = 写っている確率")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title("全パッチのロジットを 1 つの数 s にまとめる", fontsize=10)
    text_panel(fig.add_subplot(gs[1, 4]), [
        ("② L_pres: 写っているか", 13),
        (r"$s = \log \frac{1}{196}\sum_i e^{z_i}$", 12),
        (r"$\mathcal{L}_{pres} = \mathrm{BCE}(\sigma(s), y)$", 12),
        ("ポジ y = 1: z 全体を上げる", 10),
        ("ネガ y = 0: z 全体を下げる", 10),
        ("ネガ = 同じ画像に、写っていない", 10),
        ("カテゴリのプロンプトを入れたもの", 10),
        ("(バッチの半分の件数)", 10),
    ])

    marks.append(("align", len(fig.axes)))
    # ── 3. L_align ──
    ax = fig.add_subplot(gs[2, 0:3])
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.imshow(unnorm(ref), extent=(0.1, 1.5, 2.2, 3.6))
    ax.text(0.8, 2.0, "参照の切り出し", ha="center", fontsize=9)
    tok_x = np.linspace(2.3, 5.3, 10)
    for k, xx in enumerate(tok_x):
        lab = ["CLS", "IMG"][k] if k < 2 else ("…" if k == 7 else ("/IMG" if k == 8 else ("SEP" if k == 9 else f"p{k-1}")))
        ax.add_patch(Rectangle((xx - 0.13, 2.65), 0.26, 0.5, fc="#cfe3f5" if 1 < k < 8 else "#eeeeee", ec="0.4"))
        ax.text(xx, 2.9, lab, ha="center", va="center", fontsize=6)
    ax.add_patch(Rectangle((2.1, 2.45), 3.4, 0.9, fill=False, ec="tab:blue", ls="--"))
    ax.text(3.8, 3.5, r"MiniLM-L6 の出力 $h_1 \dots h_L$", ha="center", fontsize=9, color="tab:blue")
    ax.annotate("", xy=(6.2, 2.9), xytext=(5.55, 2.9), arrowprops=dict(arrowstyle="-|>", color="0.4"))
    ax.text(5.9, 3.15, "平均", ha="center", fontsize=8)
    ax.add_patch(Rectangle((6.25, 2.65), 0.35, 0.5, fc="tab:blue", ec="0.3"))
    ax.text(6.42, 2.4, "e", ha="center", fontsize=11, color="tab:blue")
    ax.text(0.8, 1.0, f'"{name}"', ha="center", fontsize=12, family="monospace")
    ax.annotate("", xy=(2.1, 1.0), xytext=(1.6, 1.0), arrowprops=dict(arrowstyle="-|>", color="0.4"))
    ax.add_patch(Rectangle((2.1, 0.7), 3.4, 0.6, fc="#f3f3f3", ec="0.5"))
    ax.text(3.8, 1.0, "元の MiniLM\n(テキストの経路、凍結)", ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(6.2, 1.0), xytext=(5.55, 1.0), arrowprops=dict(arrowstyle="-|>", color="0.4"))
    ax.add_patch(Rectangle((6.25, 0.75), 0.35, 0.5, fc="tab:green", ec="0.3"))
    ax.text(6.42, 0.45, "t", ha="center", fontsize=11, color="tab:green")
    ax.annotate("", xy=(7.4, 2.2), xytext=(6.75, 2.85), arrowprops=dict(arrowstyle="-", color="0.5"))
    ax.annotate("", xy=(7.4, 1.8), xytext=(6.75, 1.0), arrowprops=dict(arrowstyle="-", color="0.5"))
    ax.text(8.6, 2.0, f"cos(e, t) = {cos_pp:.2f}\n(ネガの {neg_name} 参照では {cos_np:.2f})",
            ha="center", va="center", fontsize=10, bbox=dict(fc="white", ec="0.6"))
    text_panel(fig.add_subplot(gs[2, 3:5]), [
        ("③ L_align: テキストの埋め込みに寄せる", 13),
        (r"$\mathcal{L}_{align} = 1 - \cos(e,\ t_{name})$", 12),
        ("e: 画像 (or 音声) を入れたときの MiniLM の出力の", 10),
        ("    平均 (sentence-transformers の文埋め込みと同じ形)", 10),
        ("t: カテゴリ名を元の MiniLM に通した文埋め込み", 10),
        ("同じ物体なら、テキストと同じ向きの埋め込みに", 10),
        ("(OmniDeBERTa の L_cos)", 10),
    ], dy=0.1)

    marks.append(("dist_image", len(fig.axes)))
    # ── 4. L_dist ──
    sub = gs[3, :].subgridspec(2, 5, height_ratios=[1, 1], hspace=0.75, wspace=0.28)
    show_img(fig.add_subplot(sub[0, 0]), unnorm(ref), g_ref, f"参照の切り出し\n16×16 px のパッチ {g_ref}×{g_ref} = {g_ref ** 2} 個")
    ax = fig.add_subplot(sub[0, 1])
    ax.imshow(rgb_t.reshape(g_ref, g_ref, 3), interpolation="nearest")
    ax.set_title("教師: 凍結 DINOv3 のパッチ特徴 f_j\n(384 次元、PCA 3 成分を RGB で表示)", fontsize=9)
    ax.axis("off")
    ax = fig.add_subplot(sub[0, 2])
    ax.imshow(rgb_p.reshape(g_ref, g_ref, 3), interpolation="nearest")
    ax.set_title("生徒: W_img · h_j (MiniLM のパッチ j の\n出力を Linear で写したもの、同じ PCA)", fontsize=9)
    ax.axis("off")
    show_patches(fig.add_subplot(sub[0, 3]), cos_img, g_ref, f"パッチごとの cos (平均 {cos_img.mean():.2f})",
                 cmap="viridis", vmax=1)
    text_panel(fig.add_subplot(sub[0, 4]), [
        ("④ L_dist (画像): パッチごとの蒸留", 13),
        (r"$\frac{1}{49}\sum_j \left(1 - \cos(W_{img} h_j,\ f_j)\right)$", 12),
        ("生のピクセルを入れた MiniLM に、", 10),
        ("DINOv3 と同じ特徴を各パッチで作らせる", 10),
        ("(DINOv3 は学習時の教師だけ)", 10),
    ], dy=0.2)
    # 音声
    marks.append(("dist_audio", len(fig.axes)))
    ax = fig.add_subplot(sub[1, 0:3])
    mshow = np.asarray(mel_all[jc, :ml], dtype=np.float32).T
    ax.imshow(mshow, origin="lower", aspect="auto", cmap="magma", extent=(0, ml, 0, 128))
    for k in range(K + 1):
        ax.axvline(32 * k, color="white", lw=1.0)
    for f in range(0, ml, 4):
        ax.plot([f, f], [0, 10], color="cyan", lw=0.4)
    ax.set_xlim(0, ml)
    ax.set_xlabel("フレーム (10 ms)  |  白線 = mn10 の 1 トークン (32 フレーム = 320 ms)  |  水色 = MiniLM の音声トークン (4 フレーム = 40 ms)",
                  fontsize=9)
    ax.set_ylabel("mel bin")
    ax.set_title(f"音声: log-mel (FSD50K {args.clip}, {ml / 100:.1f} 秒)。MiniLM の音声トークン 8 個を平均 → mn10 のトークン 1 個と比べる",
                 fontsize=10)
    ax2 = fig.add_subplot(sub[1, 3])
    ax2.bar(np.arange(K), cos_aud, color="tab:purple")
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("mn10 トークン k (320 ms ごと)")
    ax2.set_title(f"トークンごとの cos (平均 {cos_aud.mean():.2f})", fontsize=10)
    text_panel(fig.add_subplot(sub[1, 4]), [
        ("④ L_dist (音声): 時間を揃えた蒸留", 13),
        (r"$\frac{1}{K}\sum_k \left(1 - \cos(W_{aud} \bar h_k,\ g_k)\right)$", 12),
        (r"$\bar h_k$ = MiniLM の音声トークン 8 個の平均", 10),
        (r"$g_k$ = mn10 のトークン (960 次元)", 10),
        ("(mn10 は学習時の教師だけ)", 10),
    ], dy=0.2)

    foot = fig.text(0.5, 0.012, "合計 (モダリティごと):  L = L_heat + 0.5·L_pres + 1.0·L_align + 1.0·L_dist      "
             "(ポジ 128 件 + ネガ 64 件のバッチの平均。L_align と L_dist はポジのみ)", ha="center", fontsize=12)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=100)
    print(f"saved {args.out}")

    # 損失ごとにも 1 枚ずつ保存する (その節の axes とその文字を囲む範囲を切り出す): <out>_<名前>.png
    from matplotlib.transforms import Bbox
    sup.set_visible(False)   # 1 枚ずつの図には全体のタイトルと合計の式を入れない
    foot.set_visible(False)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    stem, ext = os.path.splitext(args.out)
    ends = [i for _, i in marks[1:]] + [len(fig.axes)]
    for (nm, i0), i1 in zip(marks, ends):
        boxes = [a.get_tightbbox(rend) for a in fig.axes[i0:i1]]
        for a in fig.axes[i0:i1]:   # text_panel の文字は axes の外にはみ出すので、文字の範囲も足す
            boxes += [t.get_window_extent(rend) for t in a.texts]
        bb = Bbox.union([b for b in boxes if b is not None and b.width > 0])
        bb = bb.transformed(fig.dpi_scale_trans.inverted()).padded(0.15)
        path = f"{stem}_{nm}{ext}"
        fig.savefig(path, dpi=130, bbox_inches=bb)
        print(f"saved {path}")

    # パネルごとにも 1 枚ずつ、タイトルなしで保存する: <out の stem>/<節>_<パネル>.png (式の文字だけの欄は飛ばす)
    panel_names = {"heat": ["ref", "target", "teacher", "student"],
                   "pres": ["neg_ref", "logit_pos", "logit_neg", "sigmoid"],
                   "align": ["diagram"],
                   "dist_image": ["ref_patches", "teacher_feat", "student_feat", "cos"],
                   "dist_audio": ["logmel", "cos"]}
    pdir = stem
    os.makedirs(pdir, exist_ok=True)
    for (nm, i0), i1 in zip(marks, ends):
        axes = [a for a in fig.axes[i0:i1] if not getattr(a, "_text_panel", False)]
        assert len(axes) == len(panel_names[nm]), (nm, len(axes))
        for a, pn in zip(axes, panel_names[nm]):
            a.set_title("")
            if not len(a.get_xticks()) or not a.axison:   # 画像のパネルの下の説明 (s の値など) も消す
                a.set_xlabel("")
            fig.canvas.draw()
            bb = a.get_tightbbox(rend).transformed(fig.dpi_scale_trans.inverted()).padded(0.04)
            path = os.path.join(pdir, f"{nm}_{pn}{ext}")
            fig.savefig(path, dpi=150, bbox_inches=bb)
            print(f"saved {path}")


if __name__ == "__main__":
    main()
