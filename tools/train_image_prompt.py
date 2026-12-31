"""
train_image_prompt.py - 幅広く使える画像プロンプト (image_prompt.OmniMatchPilot) の学習と評価 (docs/image_prompt.md)

元の MiniPilot の学習データ (LVIS / Mapillary / VG) だけを使う。GCA とヘッドは MiniPilot のテキスト用のまま凍結。
  cat  : 同じ種類の物   (LVIS / Mapillary、tools/precompute_vp.py のキャッシュ)
  vg   : 同じ説明の領域 (物・部分・色・素材・模様・状態、tools/build_vg_groups.py)
         同じ画像にある「名詞は同じで色が違う」領域は不正解。名詞が同じで違うと言い切れない領域は損失から外す
  inst : まったく同じ物 (VG の 1 枚を、違う切り出し・明るさ・左右反転の 2 枚にする)
損失 = ヒートマップの CE + 0.5 × presence の BCE (写っていないものの見本) + 名前の文埋め込みに近づける + DINOv3 の蒸留。

使い方:
  学習: tools/run_image_prompt.sh (事前学習 → この学習 → 評価)
  評価: bash tools/run_gpu0.sh tools/train_image_prompt.py --eval-only --resume ./result/ckpts_ip_omni_distill_full/best_model.pth --out <フォルダ>
  元の omni を同じ問題で測る: --old-omni ./result/ckpts_omni_img20_conv224/best_image.pth --out <フォルダ>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from image_prompt import OmniMatchPilot  # noqa: E402
from model import presence_score  # noqa: E402
from test import load_tiny  # noqa: E402
from train import auroc  # noqa: E402
from train_vp import VPCache  # noqa: E402

R, DEV, G = "/data2/kato/dataset", "cuda", 14
COLOR = set("red blue green yellow orange purple pink brown black white gray".split())
PART = set("head leg hand ear tail arm wheel handle nose eye face wing mouth neck paw horn beak trunk mane foot feet finger tire windshield "
           "headlight roof knob lid collar sleeve button strap stem hoof".split())
KINDS = ("物", "部分", "色", "素材", "模様", "状態")


class Store:
    """縮小画像キャッシュ (224 = target 用、512 = 見本用)。枠は元画像の大きさで割った相対座標で扱うので、縦横比の歪みは打ち消される。"""

    def __init__(self, root=R):
        self.root = root
        self.size = {k: tuple(v) for k, v in json.load(open(f"{root}/img_cache_512/index.json")).items()}

    @staticmethod
    def in_part(path, frac):
        """画像の無作為な一部 (キャッシュの 256 フォルダ = パスのハッシュの先頭のうち、前から frac の分) に入るか。"""
        return int(os.path.basename(os.path.dirname(D.image_cache_path("", path))), 16) < 256 * frac

    def load(self, path, s):
        return Image.open(D.image_cache_path(f"{self.root}/img_cache_{s}", path)).convert("RGB")


MEAN, STD = (torch.tensor(v).view(1, 3, 1, 1) * 255 for v in (D._FULL_MEAN, D._FULL_STD))


def u8(im, size):
    """PIL → (3, size, size) uint8。DataLoader の受け渡しを軽くするため、正規化は to_gpu でやる。"""
    im = im if im.size == (size, size) else im.resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.array(im)).permute(2, 0, 1)


def to_gpu(b):
    return [(t.float() - MEAN.to(DEV)) / STD.to(DEV) if t.dtype == torch.uint8 else t for t in (t.to(DEV, non_blocking=True) for t in b)]


def free_cpu(_=None):
    """モデルを読むと本体が 1 コアに固定され、DataLoader のプロセスにも引き継がれるので、全コアを使えるように戻す。"""
    os.sched_setaffinity(0, range(os.cpu_count()))


def cover(b, g=G):
    """相対 xyxy の枠 (K, 4) → 各マスを覆う割合の最大 (g²,)。"""
    e = np.arange(g + 1) / g
    ox = np.clip(np.minimum(b[:, 2:3], e[1:]) - np.maximum(b[:, 0:1], e[:-1]), 0, None) * g
    oy = np.clip(np.minimum(b[:, 3:4], e[1:]) - np.maximum(b[:, 1:2], e[:-1]), 0, None) * g
    return (oy[:, :, None] * ox[:, None, :]).max(0).reshape(-1).astype(np.float32)


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


class VG:
    def __init__(self, store, val: bool, frac: float = 1.0):
        z = np.load(f"{R}/vg_groups/groups.npz")
        paths = {int(os.path.splitext(os.path.basename(p))[0]): p for p in store.size if "/vg/" in p and (frac >= 1 or store.in_part(p, frac))}
        k = np.flatnonzero((z["val"] == val) & np.isin(z["image_id"], np.array(sorted(paths))))
        self.img, self.group = z["image_id"][k], z["group"][k]
        ids, inv = np.unique(self.img, return_inverse=True)
        self.path = [paths[int(i)] for i in ids]
        self.im = inv
        wh = np.array([store.size[p] for p in self.path], np.float32)[inv]
        b = z["bbox"][k]
        self.box = np.clip(np.stack([b[:, 0] / wh[:, 0], b[:, 1] / wh[:, 1], (b[:, 0] + b[:, 2]) / wh[:, 0], (b[:, 1] + b[:, 3]) / wh[:, 1]], 1), 0, 1)
        ok = ((self.box[:, 2] - self.box[:, 0]) > 0.01) & ((self.box[:, 3] - self.box[:, 1]) > 0.01)
        self.img, self.group, self.im, self.box = self.img[ok], self.group[ok], self.im[ok], self.box[ok]
        self.g = json.load(open(f"{R}/vg_groups/groups.json"))
        nouns = sorted({q["noun"] for q in self.g})
        nid = {n: i for i, n in enumerate(nouns)}
        self.noun = np.array([nid[q["noun"]] for q in self.g])
        self.color = [next(iter(c)) if len(c := COLOR & set(q["mods"])) == 1 else None for q in self.g]
        self.kind = ["部分" if not q["mods"] and q["noun"] in PART else "物" if not q["mods"] else q["kinds"][0] if len(q["kinds"]) == 1 else "複数" for q in self.g]
        self.of_im = self._index(self.im, len(self.path))
        self.of_group = self._index(self.group, len(self.g))
        t = np.unique(self.im.astype(np.int64) * len(self.g) + self.group)          # (画像, グループ) の組 = target
        self.t_im, self.t_g = t // len(self.g), t % len(self.g)
        n_im = np.bincount(self.t_g, minlength=len(self.g))
        ok = n_im[self.t_g] >= 2                                                    # 別の画像に見本がある
        self.t_im, self.t_g = self.t_im[ok], self.t_g[ok]
        # 多いグループに偏らないよう 1/√(件数) で引く。修飾語ありとなしは半々
        w = n_im[self.t_g] ** -0.5
        has = np.array([bool(q["mods"]) for q in self.g])[self.t_g]
        w[has], w[~has] = w[has] / w[has].sum(), w[~has] / w[~has].sum()
        self.cum = np.cumsum(w / w.sum())
        # 同じ画像に、名詞は同じで色が違う (枠がほぼ重ならない) 領域がある target
        self.hard = [(int(i), int(g)) for i, g in zip(self.t_im, self.t_g) if self.color[g] and len(self.g[g]["mods"]) == 1 and self.conflict(i, g)]

    @staticmethod
    def _index(key, n):
        o = np.argsort(key, kind="stable")
        return o, np.searchsorted(key[o], np.arange(n + 1))

    def rows(self, ix, k):
        return ix[0][ix[1][k]:ix[1][k + 1]]

    def split(self, i, g):
        """画像 i の領域を、グループ g の (正解, 色が違うので不正解, 名詞が同じだが分からない) に分ける。"""
        r = self.rows(self.of_im, i)
        r = r[self.noun[self.group[r]] == self.noun[g]]
        pos = r[self.group[r] == g]
        c = self.color[g]
        neg = [q for q in r if c and self.color[self.group[q]] not in (None, c)]
        neg = [q for q in neg if all(iou(self.box[q], self.box[p]) < 0.1 for p in pos)]
        s = set(pos.tolist()) | set(neg)
        return pos, neg, [q for q in r if q not in s]

    def conflict(self, i, g):
        return len(self.split(i, g)[1]) > 0


class Pairs(Dataset):
    """1 件 = target (224) / 見本の切り出し (224) と枠 / 正解の分布 / 損失から外すマス / 写っていないものの見本と枠 / その有無 / 名前の番号 / 番号。"""

    def __init__(self, store, vg, cats, mix, n, fixed=None, seed=0):
        self.s, self.vg, self.cats, self.mix, self.n, self.fixed, self.seed = store, vg, cats, np.cumsum(mix), n, fixed, seed
        self.jit = transforms.ColorJitter(0.3, 0.3, 0.3)
        self.pad = 0.5                                             # 見本の切り出しで枠の各辺を広げる割合 (0.5 = 枠の 2 倍の範囲。元の omni を測るときだけ 0.1)
        names = [sorted(c.cat_names) for c in cats]                # 見本の名前 (omni の補助の損失用)。まったく同じ物は −1
        self.texts = [c.cat_names[k] for c, q in zip(cats, names) for k in q] + [" ".join([*g["mods"], g["noun"]]) for g in vg.g]
        off = np.cumsum([0] + [len(q) for q in names])
        self.cat_id, self.vg_off = [{k: int(o) + j for j, k in enumerate(q)} for q, o in zip(names, off)], int(off[-1])

    def __len__(self):
        return self.n if self.fixed is None else len(self.fixed)

    def crop(self, im, b, size, pad, flip):
        """枠の各辺を pad だけ広げて size × size にする (tools/build_vp_crops.py と同じ) → (切り出し, 切り出し内の枠)。"""
        w, h = b[2] - b[0], b[3] - b[1]
        l, t, r, d = max(0, b[0] - pad * w), max(0, b[1] - pad * h), min(1, b[2] + pad * w), min(1, b[3] + pad * h)
        W, H = im.size
        x = u8(im.resize((size, size), Image.BICUBIC, box=(l * W, t * H, r * W, d * H)), size)
        q = [(b[0] - l) / (r - l), (b[1] - t) / (d - t), (b[2] - l) / (r - l), (b[3] - t) / (d - t)]
        return (x.flip(-1), torch.tensor([1 - q[2], q[1], 1 - q[0], q[3]])) if flip else (x, torch.tensor(q))

    def ref(self, path, b, flip=False, jitter=False):
        im = self.s.load(path, 512)
        if jitter:
            im = self.jit(im)
        x, q = self.crop(im, [float(v) for v in b], 224, self.pad, flip)
        return x, q.float()

    def cat_ref(self, c, j):
        p = c.img_path[int(c.ref_img[j])]
        W, H = self.s.size[os.path.abspath(p)]
        return p, np.clip(c.ref_bbox[j] / np.array([W, H, W, H]), 0, 1)

    def pick(self, rng):
        k = int(np.searchsorted(self.mix, rng.random() * self.mix[-1], side="right"))
        if k == 0:
            c = 0 if rng.random() < 0.75 else 1                    # LVIS : Mapillary (target の数の比に近い)
            return "cat", c, int(self.cats[c].use[rng.randrange(len(self.cats[c].use))])
        if k == 1:
            if rng.random() < 0.2:
                return ("vg", *self.vg.hard[rng.randrange(len(self.vg.hard))])
            t = min(int(np.searchsorted(self.vg.cum, rng.random())), len(self.vg.t_im) - 1)
            return "vg", int(self.vg.t_im[t]), int(self.vg.t_g[t])
        return "inst", rng.randrange(len(self.vg.im)), 0

    def __getitem__(self, i):
        fix = self.fixed is not None
        rng = random.Random(self.seed * 1_000_003 + i) if fix else random.Random(torch.initial_seed() * 1_000_003 + i)
        kind, a, b = self.fixed[i] if fix else self.pick(rng)
        flip, v, ign, neg = (not fix) and rng.random() < 0.5, self.vg, np.zeros(G * G, bool), None
        if kind == "cat":
            c = self.cats[a]
            img, cov = u8(self.s.load(c.paths[b], 224), 224), c.cov[b].astype(np.float32)
            r = self.ref(*self.cat_ref(c, c.pick_ref(b, rng)), flip)
            j = c.pick_neg(b, rng)[0]
            neg = self.cat_ref(c, j) if j >= 0 else None
        elif kind == "vg":
            pos, _, unk = v.split(a, b)
            img, cov = u8(self.s.load(v.path[a], 224), 224), cover(v.box[pos])
            if unk:
                ign = (cover(v.box[unk]) > 0.25) & (cov == 0)
            q = v.rows(v.of_group, b)
            q = q[v.im[q] != a]
            j = int(q[rng.randrange(len(q))])
            r = self.ref(v.path[v.im[j]], v.box[j], flip)
            have = set(v.noun[v.group[v.rows(v.of_im, a)]].tolist())
            for _ in range(20):                                    # その画像の説明に出てこない名詞の見本
                j = rng.randrange(len(v.im))
                if v.noun[v.group[j]] not in have:
                    neg = (v.path[v.im[j]], v.box[j])
                    break
        else:
            for _ in range(50):                                    # 画像の大半を占める枠は問題にならない
                x1, y1, x2, y2 = (float(q) for q in v.box[a])
                if fix or (x2 - x1) * (y2 - y1) < 0.4:
                    break
                a = rng.randrange(len(v.im))
            im = self.s.load(v.path[v.im[a]], 512)
            for _ in range(20):
                s = 0.5 + 0.5 * rng.random()
                l, t = rng.random() * (1 - s), rng.random() * (1 - s)
                if max(0, min(x2, l + s) - max(x1, l)) * max(0, min(y2, t + s) - max(y1, t)) >= 0.6 * (x2 - x1) * (y2 - y1):
                    break
            else:
                l, t, s = 0.0, 0.0, 1.0
            W, H = im.size
            view = im.resize((224, 224), Image.BICUBIC, box=(l * W, t * H, (l + s) * W, (t + s) * H))
            img = u8(view if fix else self.jit(view), 224)
            f = rng.random() < 0.5
            move = lambda q: np.stack([(1 - (q[:, 2] - l) / s) if f else (q[:, 0] - l) / s, (q[:, 1] - t) / s,  # noqa: E731
                                       (1 - (q[:, 0] - l) / s) if f else (q[:, 2] - l) / s, (q[:, 3] - t) / s], 1).clip(0, 1)
            if f:
                img = img.flip(-1)
            cov = cover(move(v.box[a:a + 1]))
            o = v.rows(v.of_im, v.im[a])                           # 同じ名詞の別の物は、同じに見えるかもしれないので損失から外す
            o = o[(o != a) & (v.noun[v.group[o]] == v.noun[v.group[a]])]
            if len(o):
                ign = (cover(move(v.box[o])) > 0.25) & (cov == 0)
            r = self.ref(v.path[v.im[a]], v.box[a], flip, jitter=not fix)
        n = self.ref(*neg) if neg is not None else r
        lab = self.cat_id[a][int(self.cats[a].t_cat[b])] if kind == "cat" else self.vg_off + b if kind == "vg" else -1
        cov = torch.from_numpy(cov)
        return (img, *r, cov / cov.sum().clamp(min=1e-8), torch.from_numpy(ign), *n, float(neg is not None), lab, i)


def limit(c, store, frac=1.0):
    """カテゴリのキャッシュの target と見本を、縮小画像のある画像 (30 枚だけ無い) の一部に絞る。見本が 2 件未満になるカテゴリは一部に絞らない。"""
    has = {i: os.path.abspath(p) in store.size for i, p in c.img_path.items()}
    ok = {i: has[i] and (frac >= 1 or store.in_part(p, frac)) for i, p in c.img_path.items()}
    h, r = (np.array([m[int(i)] for i in c.ref_img]) for m in (has, ok))
    c.refs_of_cat = {k: v[r[v]] if r[v].sum() >= 2 else v[h[v]] for k, v in c.refs_of_cat.items() if h[v].any()}
    c.neg_of_img = {i: v[np.isin(v, list(c.refs_of_cat))] for i, v in c.neg_of_img.items()} if not h.all() else c.neg_of_img
    c.use = np.array([t for t, (i, k) in enumerate(zip(c.t_img.tolist(), c.t_cat.tolist()))
                      if ok[i] and k in c.refs_of_cat and (c.ref_img[c.refs_of_cat[k]] != i).any()])
    return c


def heat_ce(z, dist, ign):
    z = z.float().masked_fill(ign, -1e4)
    return -(dist * F.log_softmax(z, -1)).sum(-1)


# ─── 評価 ──────────────────────────────────────────────────────────────────────

def build_val(store, vg, cats, n=2000):
    """評価の問題 (seed 固定)。名前 → fixed のリスト。"""
    rng = random.Random(0)
    pick = lambda q, k=n: rng.sample(q, min(k, len(q)))  # noqa: E731
    out = {"LVIS": [("cat", 0, i) for i in pick(cats[0].use.tolist())], "Mapillary": [("cat", 1, i) for i in pick(cats[1].use.tolist())]}
    by = defaultdict(lambda: defaultdict(list))
    for i, g in zip(vg.t_im.tolist(), vg.t_g.tolist()):
        by[vg.kind[g]][g].append(i)
    for k in KINDS:                                                # グループごとに最大 20 件 (多いグループに偏らせない)
        out[k] = pick([("vg", i, g) for g, s in sorted(by[k].items()) for i in rng.sample(s, min(20, len(s)))], n // 2)
    out["色の区別"] = pick([("vg", i, g) for i, g in vg.hard])
    a = (vg.box[:, 2] - vg.box[:, 0]) * (vg.box[:, 3] - vg.box[:, 1])
    out["同じ物"] = [("inst", i, 0) for i in pick(np.flatnonzero(a < 0.2).tolist())]
    return out


@torch.no_grad()
def evaluate(fn, val, ds_of, workers) -> dict:
    """fn(img, ref, box) → ロジット。PA = 一番高いマスが正解 (半分以上覆われたマス、なければ一番覆われたマス) に入る割合。"""
    c = torch.arange(G) / G
    res = {}
    for name, fixed in val.items():
        ds = ds_of(fixed)
        pa, ce, sp, sn, hard = [], [], [], [], []
        for b in DataLoader(ds, batch_size=250, num_workers=workers, pin_memory=True, worker_init_fn=free_cpu):
            idx = b[-1].tolist()
            b = to_gpu(b[:-1])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, zn = fn(*b[:3]).float(), fn(b[0], *b[5:7]).float()
            d, ign = b[3], b[4]
            hit = d >= 0.5 * d.amax(-1, keepdim=True)
            pa.append(hit.gather(1, z.masked_fill(ign, -1e4).argmax(-1)[:, None])[:, 0].float())
            ce.append(heat_ce(z, d, ign))
            has = b[7].bool()
            sp.append(presence_score(z)), sn.append(presence_score(zn)[has])
            if name == "色の区別":                                 # 同じ画像の、同じ名詞で色が違う領域より高いか
                for q, k in zip(z, idx):
                    _, i, g = fixed[k]
                    pos, neg, _ = ds.vg.split(i, g)
                    m = lambda r: max(float((q * w).sum() / w.sum()) for w in (torch.from_numpy(cover(ds.vg.box[[x]])).to(DEV) for x in r))  # noqa: E731
                    hard.append(float(m(pos) > m(neg)))
        r = {"pa": float(torch.cat(pa).mean()) * 100, "ce": float(torch.cat(ce).mean()), "n": len(ds),
             "presence": auroc(torch.cat(sp).cpu().numpy(), n) * 100 if len(n := torch.cat(sn).cpu().numpy()) else float("nan")}
        if hard:
            r["正しい色を選ぶ"] = float(np.mean(hard)) * 100
        res[name] = r
    res["loss"] = float(np.mean([r["ce"] for r in res.values()]))
    return res


def fmt(r):
    return f"loss {r['loss']:.4f}  " + "  ".join(f"{k} {v['pa']:.1f}/{v['presence']:.1f}" + (f" 色 {v['正しい色を選ぶ']:.1f}" if "正しい色を選ぶ" in v else "")
                                                 for k, v in r.items() if k != "loss")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--out", default="./result/ckpts_ip")
    p.add_argument("--mix", default="0.65,0.25,0.10", help="cat, vg, inst の割合")
    p.add_argument("--old-omni", default=None, help="元の omni (best_image.pth) を同じ問題で測って終わる")
    p.add_argument("--steps", type=int, default=24000)
    p.add_argument("--eval-every", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--images", type=float, default=1.0, help="学習に使う画像の割合 (小さく試すとき)")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-n", type=int, default=2000)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--resume", default=None, help="始めの重み (pretrain_ip_distill.py の best_model.pth)")
    p.add_argument("--img-root", default=R, help="img_cache_224 / img_cache_512 のある場所 (SSD に置いたコピーなど)")
    p.add_argument("--save-every", type=int, default=0, help="この回数ごとに途中経過 (out/last.pth) を保存する。あれば自動で続きから始め、終わったら消す")
    a = p.parse_args()
    torch.manual_seed(a.seed), random.seed(a.seed), np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    lf = open(os.path.join(a.out, "train.log"), "a")

    def log(m):
        m = f"[{time.strftime('%m-%d %H:%M:%S')}] {m}"
        print(m, flush=True), lf.write(m + "\n"), lf.flush()
    t0, store = time.time(), Store(a.img_root)
    cv = [limit(VPCache(f"{R}/vp_cache_{n}", "val"), store) for n in ("lvis", "mapillary")]
    vv = VG(store, True)
    val = build_val(store, vv, cv, a.val_n)

    def ds_of(f, pad=0.5):
        ds = Pairs(store, vv, cv, [1, 0, 0], 0, fixed=f)
        ds.pad = pad
        return ds
    log(f"args {json.dumps(vars(a))}  評価の件数 { {k: len(v) for k, v in val.items()} }  準備 {time.time() - t0:.0f}s")
    if a.old_omni:
        from eval_anomaly import Pilot
        om = Pilot(a.base_ckpt, a.old_omni).omni
        r = evaluate(om.forward_image, val, lambda f: ds_of(f, 0.1), a.workers)
        json.dump(r, open(os.path.join(a.out, "eval.json"), "w"), ensure_ascii=False, indent=1)
        return log(f"[元の omni] {fmt(r)}")
    model = OmniMatchPilot(load_tiny(a.base_ckpt)).to(DEV)
    if a.resume:
        model.load_state_dict(torch.load(a.resume, map_location=DEV, weights_only=True)["state"], strict=False)
    model.eval()
    if a.eval_only:
        r = evaluate(model, val, ds_of, a.workers)
        json.dump(r, open(os.path.join(a.out, "eval.json"), "w"), ensure_ascii=False, indent=1)
        return log(fmt(r))
    mix = [float(q) for q in a.mix.split(",")]
    last, start = os.path.join(a.out, "last.pth"), 0
    ck = torch.load(last, map_location="cpu", weights_only=False) if a.save_every and os.path.exists(last) else None
    if ck:
        start = ck["step"]
        torch.manual_seed(a.seed + start)                          # 続きでは、前と違う問題を引く
    ds = Pairs(store, VG(store, False, a.images), [limit(VPCache(f"{R}/vp_cache_{n}", "train"), store, a.images) for n in ("lvis", "mapillary")],
               mix, (a.steps - start) * a.batch_size)
    log(f"学習: VG の target {len(ds.vg.t_im):,} (色が違う同じ名詞つき {len(ds.vg.hard):,})  LVIS {len(ds.cats[0].use):,}  Mapillary {len(ds.cats[1].use):,}")
    params = [q for q in model.parameters() if q.requires_grad]
    log(f"学習するパラメータ {sum(q.numel() for q in params):,}  準備 {time.time() - t0:.0f}s")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * s / a.steps))))
    dl = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers, pin_memory=True, drop_last=True, prefetch_factor=2, worker_init_fn=free_cpu)
    best, hist, run, t0 = math.inf, [], [], time.time()
    if ck:
        miss = set(model.trainable_state_dict()) - set(ck["state"])
        assert not miss, miss
        model.load_state_dict(ck["state"], strict=False)
        opt.load_state_dict(ck["opt"]), sch.load_state_dict(ck["sch"])
        best, hist = ck["best"], ck["hist"]
        log(f"{start} 回目の途中経過から再開")
        del ck
    table = torch.cat([model.text_embedding(ds.texts[k:k + 512]) for k in range(0, len(ds.texts), 512)]).clone()
    log(f"見本の名前 {len(ds.texts):,}")
    model.train()
    for step, b in enumerate(dl, start + 1):
        img, ref, box, dist, ign, nref, nbox, has, lab, _ = to_gpu(b)
        B, k = len(img), len(img) // 2                             # presence の不正解は半分の画像にだけ入れる
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pr = model.encode(torch.cat([ref, nref[:k]]), torch.cat([box, nbox[:k]]))
            z = model.heat(torch.cat([img, img[:k]]), pr).float()
            align, dist_l = model.aux(pr, table[lab.clamp(min=0)], (lab >= 0).float(), ref)
        ce = heat_ce(z[:B], dist, ign).mean()
        w = torch.cat([torch.ones(B, device=DEV), has[:k].float()])
        y = torch.cat([torch.ones(B, device=DEV), torch.zeros(k, device=DEV)])
        pres = (F.binary_cross_entropy_with_logits(presence_score(z), y, reduction="none") * w).sum() / w.sum()
        opt.zero_grad(set_to_none=True)
        (ce + 0.5 * pres + align + dist_l).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(), sch.step()
        run.append(torch.stack([ce.detach(), pres.detach(), align.detach(), dist_l.detach()]))
        if step % 200 == 0:
            q = torch.stack(run).mean(0).tolist()
            log(f"{step}/{a.steps} ce {q[0]:.4f} presence {q[1]:.4f}  名前 {q[2]:.3f} DINOv3 {q[3]:.3f}  {time.time() - t0:.0f}s")
            run = []
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            r = evaluate(model, val, ds_of, a.workers)
            model.train()
            log(f"[val {step}] {fmt(r)}")
            hist.append({"step": step, **r})
            json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), ensure_ascii=False, indent=1)
            if r["loss"] < best:
                best = r["loss"]
                torch.save({"state": model.trainable_state_dict(), "args": vars(a), "step": step, "val": r}, os.path.join(a.out, "best_model.pth"))
        if a.save_every and step % a.save_every == 0:
            torch.save({"state": model.trainable_state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "step": step, "best": best, "hist": hist}, last + ".tmp")
            os.replace(last + ".tmp", last)
    if a.save_every and os.path.exists(last):
        os.remove(last)


if __name__ == "__main__":
    main()
