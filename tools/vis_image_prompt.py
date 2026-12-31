"""
vis_image_prompt.py - 画像プロンプト (image_prompt.OmniMatchPilot) と元の omni のヒートマップを並べる

  general_<名前>.png : 評価用の問題から種類ごとに 2 件 (build_val の並びの先頭 = 無作為、結果を見て選んでいない)
  mvtec_<名前>.png   : MVTec の全カテゴリ。種類と画像の選び方は vis_anomaly_vp.py と同じ固定の規則。見本 1 枚、正常画像なし

使い方: bash tools/run_gpu0.sh tools/vis_image_prompt.py [omni_distill_full]  (result/ckpts_ip_<名前> と result/anomaly_mvtec/ip_<名前> を使う)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag_anomaly import CATS, RES, ROOT  # noqa: E402
from eval_anomaly import EVAL, MVTec, Pilot, load_mask, upsample  # noqa: E402
from eval_anomaly_ip import load  # noqa: E402
from eval_anomaly_match import bbox  # noqa: E402
from train_image_prompt import MEAN, STD, VG, G, Pairs, R, Store, VPCache, build_val, limit, to_gpu  # noqa: E402

OUT, OLD, KEY = "./result/image_prompt", "original omni", "omni"
EN = {"LVIS": "same category", "Mapillary": "same category (street)", "物": "object", "部分": "part", "色": "colour", "素材": "material",
      "模様": "pattern", "状態": "state", "色の区別": "colour, distractor present", "同じ物": "same instance"}


def show(x, im, h=None, v=None):
    x.imshow(im)
    if h is not None:
        x.imshow(upsample(torch.from_numpy(h.astype(np.float32))[None])[0].numpy(), cmap="jet", alpha=0.5, vmin=v[0], vmax=v[1],
                 extent=(0, im.shape[1], im.shape[0], 0) if isinstance(im, np.ndarray) else None)


@torch.no_grad()
def general(ck, out):
    store = Store()
    cv = [limit(VPCache(f"{R}/vp_cache_{n}", "val"), store) for n in ("lvis", "mapillary")]
    vv = VG(store, True)
    val = build_val(store, vv, cv)
    new = load(ck)
    old = Pilot("./result/ckpts_minipilot_presence/best_model.pth", "./result/ckpts_omni_img20_conv224/best_image.pth").omni.forward_image
    fig, ax = plt.subplots(len(val), 8, figsize=(16, 2.15 * len(val)))
    for r, (name, fixed) in enumerate(val.items()):
        ds = Pairs(store, vv, cv, [1, 0, 0], 0, fixed=fixed)
        items = [ds[i] for i in range(2)]
        b = [torch.stack([it[k] for it in items]) for k in range(5)]
        g = to_gpu(b)
        ds.pad = 0.1                                               # 元の omni の見本は枠を 10% 広げた切り出し
        o = to_gpu([torch.stack([ds[i][k] for i in range(2)]) for k in range(3)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zs = [old(*o).float(), new(*g[:3]).float()]
        for i in range(2):
            x = ax[r, 4 * i:4 * i + 4]
            w = b[1][i].permute(1, 2, 0).numpy()
            x[0].imshow(w)
            q = (b[2][i] * w.shape[0]).tolist()
            x[0].add_patch(plt.Rectangle(q[:2], q[2] - q[0], q[3] - q[1], fill=False, ec="red", lw=2))
            kind, _, gi = fixed[i]
            t = f": {' '.join([*vv.g[gi]['mods'], vv.g[gi]['noun']])}" if kind == "vg" else ""
            x[0].set_title(f"{EN[name]}{t}", fontsize=8)
            im, d = b[0][i].permute(1, 2, 0).numpy(), b[3][i].numpy().reshape(G, G)
            hit = b[3][i] >= 0.5 * b[3][i].max()
            x[1].imshow(im)
            x[1].imshow(np.kron(d > 0, np.ones((16, 16))), cmap="Greens", alpha=0.45, vmin=0, vmax=1)
            x[1].set_title("target (green: answer)", fontsize=8)
            for c, (z, tag) in enumerate(zip(zs, (OLD, "new"))):
                h = z[i].cpu().numpy()
                show(x[2 + c], im, h, (float(np.median(h)), float(h.max())))
                ok = bool(hit[int(h.argmax())])
                x[2 + c].set_title(f"{tag}: {'hit' if ok else 'miss'}", fontsize=8, color="green" if ok else "red")
    for x in ax.flat:
        x.set_xticks([]), x.set_yticks([])
    fig.tight_layout(pad=0.4)
    fig.savefig(f"{OUT}/{out}", dpi=75)


def mvtec(d, key, out):
    fig, ax = plt.subplots(len(CATS), 7, figsize=(14, 2.2 * len(CATS)))
    for r, c in enumerate(CATS):
        ds, zn, zo = MVTec(ROOT, c), np.load(f"{RES}/{d}/{c}.npz"), np.load(f"{RES}/ref/{c}.npz")
        ty = np.array([x[1] for x in ds.items])
        types = [t for t in sorted(set(ty)) if t not in ("good", "combined")]
        ti = len(types) // 2
        t, o = types[ti], types[(ti + 1) % len(types)]
        order = [int(i) for i in np.random.default_rng([2026, r, ti]).permutation(np.flatnonzero(ty == t))]
        assert order[0] == int(zn[f"{t}/ref"][0]) == int(np.ravel(zo[f"{t}/ref"])[0])
        ax[r, 0].imshow(Image.open(ds.items[order[0]][0]).convert("RGB").resize((EVAL, EVAL)))
        b = (bbox(ds, order[0]) * EVAL).tolist()
        ax[r, 0].add_patch(plt.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec="red", lw=1.8))
        ax[r, 0].set_title(f"reference: {t}", fontsize=8)
        ax[r, 0].set_ylabel(c, fontsize=10)

        def mid(k):
            v = [i for i in np.flatnonzero(ty == k) if i not in order[:3]]
            return int(v[len(v) // 2])
        pics = [(mid(t), f"same: {t}"), (mid(o), f"other: {o}"), (mid("good"), "normal")]
        for j, (tag, h) in enumerate(((OLD, zo[f"{t}/{KEY}"]), ("new", zn[f"{t}/{key} 448"]))):
            h = h.astype(np.float32)
            v = h[[i for i, _ in pics]]
            for k, (i, name) in enumerate(pics):
                x = ax[r, 1 + 3 * j + k]
                if k == 1 and o == t:
                    x.axis("off")
                    continue
                show(x, Image.open(ds.items[i][0]).convert("RGB").resize((EVAL, EVAL)), None)
                x.imshow(upsample(torch.from_numpy(h[i])[None])[0].numpy(), cmap="jet", alpha=0.5, vmin=float(np.median(v)), vmax=float(v.max()))
                if ds.items[i][2]:
                    x.contour(load_mask(ds.items[i][2], EVAL), [0.5], colors="lime", linewidths=1)
                x.set_title(f"[{tag}] {name} ({np.sort(h[i])[-5:].mean():.1f})", fontsize=8)
    for x in ax.flat:
        x.set_xticks([]), x.set_yticks([])
    fig.tight_layout(pad=0.4)
    fig.savefig(f"{OUT}/{out}", dpi=75)


if __name__ == "__main__":
    n = sys.argv[1] if len(sys.argv) > 1 else "omni_distill_full"
    mvtec(f"ip_{n}", n, f"mvtec_{n}.png")
    general(f"./result/ckpts_ip_{n}", f"general_{n}.png")
