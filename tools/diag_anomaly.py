"""
diag_anomaly.py - MVTec の異常検知 (tools/eval_anomaly.py) がうまくいかない原因を切り分ける

--part image  : 画像プロンプト。見本を無関係なもの (別カテゴリの欠陥 / 灰色一色 / ノイズ) に替える、見本と同じ種類の欠陥だけで見る、
                プロンプトの特徴 (MiniLM の出力) が欠陥と正常でどれだけ違うか、別の方式 (VP: DINOv3 の特徴) ではどうか
--part text   : テキスト。無関係な語、物体名なし、文ごとの差、正解をマス目に落としたときの上限、SteerViT を 14×14 に粗くした場合、欠陥の大きさ別
--part feature: 正常画像 (train/good 30 枚) の特徴との最近傍距離で、DINOv3 の素の特徴 / GCA を通した特徴に欠陥の情報があるか
--part words  : 学習データ (VG・RefCOCO) の文に欠陥の言葉がどれだけあるか (CPU だけ)

正常画像を使う part feature は原因調査用の上限であり、ゼロショットの結果ではない。
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from eval_anomaly import DEV, EVAL, MVTec, PROMPTS, Pilot, auroc, pixel_metrics, presence_score, upsample  # noqa: E402

ROOT = "/data2/kato/dataset/MVTec"
RES = "./result/anomaly_mvtec"
CATS = sorted(p.name for p in Path(ROOT).iterdir() if p.is_dir())
TEX = ["carpet", "grid", "leather", "tile", "wood"]


def categories(sizes):
    """カテゴリを順に返す。次のカテゴリの読み込みは並行させる。"""
    dss = [MVTec(ROOT, c, sizes) for c in CATS]
    with ThreadPoolExecutor(1) as ex:
        nxt = ex.submit(dss[0].load, 8)
        for i, (c, ds) in enumerate(zip(CATS, dss)):
            cur = nxt.result()
            if i + 1 < len(CATS):
                nxt = ex.submit(dss[i + 1].load, 8)
            z = np.load(os.path.join(RES, "logits", f"{c}.npz"))
            yield c, ds, cur[0], cur[1].to(DEV), cur[2].to(DEV), {k: torch.from_numpy(z[k]) for k in z.files}


def heat(z):
    """(P, N, g²) のロジット → softmax の平均。"""
    return z.to(DEV).float().softmax(-1).mean(0)


def summary(res: dict, keys=("auroc", "pro", "f1max")):
    names = list(res[CATS[0]])
    print(f"{'':<34}" + "".join(f"{k:>9}" for k in keys) + "   PRO 模様5 / 物10")
    for n in names:
        v = {k: np.array([res[c][n].get(k, np.nan) for c in CATS]) for k in (*keys, "pro")}
        t = np.array([c in TEX for c in CATS])
        print(f"{n:<34}" + "".join(f"{np.nanmean(v[k]):9.1f}" for k in keys)
              + f"   {v['pro'][t].mean():5.1f} / {v['pro'][~t].mean():5.1f}")


# ─── 画像プロンプト ───────────────────────────────────────────────────────────

def load_vp(ckpt="./result/ckpts_vp_mix_crop112_presence/best_model.pth"):
    from train_vp import build_model
    ck = torch.load(ckpt, map_location=DEV, weights_only=True)
    vp = build_model(SimpleNamespace(**ck["args"]))
    r = vp.load_state_dict(ck["vp_state"], strict=False)
    assert not r.unexpected_keys and all(k.startswith("base.") for k in r.missing_keys), r
    return vp.eval(), ck["args"].get("ref_size", 224)


@torch.no_grad()
def part_image(a):
    pilot = Pilot(a.base_ckpt, a.omni_ckpt)
    vp, vp_size = load_vp()
    S, K = pilot.ref_size, 5
    dss = {c: MVTec(ROOT, c, (224,)) for c in CATS}

    def refs_of(c, size):
        r = [dss[c].reference(s, size) for s in range(K)]
        return [q[0] for q in r], torch.stack([q[1] for q in r]), torch.stack([q[2] for q in r]), torch.stack([q[3] for q in r])

    with ThreadPoolExecutor(8) as ex:
        R = dict(zip(CATS, ex.map(lambda c: refs_of(c, S), CATS)))
        RV = dict(zip(CATS, ex.map(lambda c: refs_of(c, vp_size), CATS)))

    # プロンプトの特徴: 欠陥と正常の見本 (同じ位置) の近さと、別カテゴリどうしの近さ
    def emb(ref, box):
        h, m = pilot.omni.embed_image(ref.to(DEV), box.to(DEV))
        return pilot.omni.pool(pilot.omni.encode(h, m, "image"), m)
    ed = torch.stack([emb(R[c][1], R[c][3]) for c in CATS])         # (15, K, d)
    en = torch.stack([emb(R[c][2], R[c][3]) for c in CATS])
    dn = (ed * en).sum(-1).mean()
    dd = torch.stack([(ed[i] @ ed[i].T)[~torch.eye(K, dtype=bool, device=DEV)].mean() for i in range(15)]).mean()
    x = ed.flatten(0, 1) @ ed.flatten(0, 1).T
    cid = torch.arange(15, device=DEV).repeat_interleave(K)
    print(f"プロンプトの特徴の cos 類似度: 欠陥と正常 (同カテゴリ・同位置) {dn:.3f}  欠陥どうし (同カテゴリ) {dd:.3f}  "
          f"欠陥どうし (別カテゴリ) {x[cid[:, None] != cid[None]].mean():.3f}")
    words = pilot.omni.text_embedding(["a scratch", "a crack", "a hole", "a stain", "broken glass", "a dog", "a person", "a car",
                                       "a texture", "a pattern", "fabric", "metal", "wood", "a wall", "a sky"])
    w = ["scratch", "crack", "hole", "stain", "broken glass", "dog", "person", "car", "texture", "pattern", "fabric", "metal",
         "wood", "wall", "sky"]
    near = [w[int(k)] for k in (ed.flatten(0, 1) @ words.T).argmax(-1)]
    print("欠陥の見本に一番近い語 (75 個):", {k: near.count(k) for k in sorted(set(near), key=near.count, reverse=True)})

    res, same = {}, {"欠陥": {True: [], False: []}, "正常": {True: [], False: []}}
    g = torch.Generator().manual_seed(0)
    gray, noise = torch.zeros(1, 3, S, S), torch.randn(1, 3, S, S, generator=g)
    full = torch.tensor([[1 / 12, 1 / 12, 11 / 12, 11 / 12]])
    for ci, (c, ds, imgs, gt, lab, z) in enumerate(categories((224,))):
        o = CATS[(ci + 7) % 15]
        far = pilot.image(imgs[224], torch.cat([R[o][1], gray, noise]), torch.cat([R[o][3], full, full]))
        zv = []
        for k in (1, 2):
            zv.append(torch.stack([torch.cat([vp(q.to(DEV), RV[c][k][s:s + 1].to(DEV).expand(len(q), -1, -1, -1),
                                                 RV[c][3][s:s + 1].to(DEV).expand(len(q), -1)).float().cpu()
                                              for q in imgs[224].split(64)]) for s in range(K)]))
        cfg = {"omni 欠陥の見本": z["omni224_defect"][:K], "omni 正常の見本": z["omni224_normal"][:K],
               "omni 別カテゴリの欠陥": far[:K], "omni 灰色一色": far[K:K + 1], "omni ノイズ": far[K + 1:],
               "VP 欠陥の見本": zv[0], "VP 正常の見本": zv[1]}
        res[c] = {}
        for n, q in cfg.items():
            rs = []
            for s in range(len(q)):
                keep = torch.ones(len(ds), dtype=torch.bool, device=DEV)
                if len(q) == K:
                    keep[R[c][0][s]] = False
                rs.append(pixel_metrics(upsample(heat(q[s:s + 1])[keep]), gt[keep], lab[keep]))
            res[c][n] = {m: float(np.mean([r[m] for r in rs])) for m in rs[0]}
        # 見本と同じ種類の欠陥の画像だけで、画像ごとの AUROC
        for n, key in (("欠陥", "omni224_defect"), ("正常", "omni224_normal")):
            for s in range(K):
                m = upsample(heat(z[key][s:s + 1]))[:, ::4, ::4].flatten(1)
                y = gt[:, ::4, ::4].flatten(1)
                rk = m.argsort(1).argsort(1).double() + 1
                P = y.sum(1).double()
                au = ((rk * y).sum(1) - P * (P + 1) / 2) / (P * (y.shape[1] - P)).clamp(min=1) * 100
                for i, it in enumerate(ds.items):
                    if it[2] and i != R[c][0][s] and P[i] > 0:
                        same[n][it[1] == ds.items[R[c][0][s]][1]].append((ci, float(au[i])))
    summary(res)
    for t, name in ((True, "見本と同じ種類の欠陥"), (False, "違う種類の欠陥")):
        v = {n: np.mean([np.mean([a for c, a in same[n][t] if c == k]) for k in {c for c, _ in same[n][t]}]) for n in same}
        print(f"{name}: 画像ごとの AUROC  欠陥の見本 {v['欠陥']:.1f}  正常の見本 {v['正常']:.1f}  (画像 × 見本 {len(same['欠陥'][t])} 組)")
    return res


# ─── テキスト ──────────────────────────────────────────────────────────────────

NONAME = ["the anomaly.", "the defect.", "the damage.", "the damaged part.", "the defective area.", "the flaw.",
          "the abnormal region.", "the broken part.", "the imperfection.", "the unusual spot."]
OTHER = ["the dog.", "the person.", "the car.", "the tree.", "the chair."]
CONCRETE = ["the scratch.", "the crack.", "the hole.", "the stain.", "the dirt."]


@torch.no_grad()
def part_text(a):
    pilot = Pilot(a.base_ckpt, a.omni_ckpt)
    res, per, sizes, pres = {}, {"pilot224": [], "steervit336": []}, [], []
    for c, ds, imgs, gt, lab, z in categories((224, 448)):
        zt = {s: pilot.text(imgs[s], NONAME + OTHER + CONCRETE) for s in (224, 448)}
        p, st = z["pilot224"][:10], z["steervit336"][:10]
        hs = heat(st)
        cfg = {"MiniPilot 10 文 (基準)": heat(p), "  物体名なし 10 文": heat(zt[224][:10]),
               "  無関係な語 (dog, car, …)": heat(zt[224][10:15]), "  具体的な欠陥 (scratch, crack, …)": heat(zt[224][15:]),
               "MiniPilot 448 (基準)": heat(z["pilot448"][:10]), "  448 物体名なし": heat(zt[448][:10]),
               "  448 具体的な欠陥": heat(zt[448][15:]),
               "  異常 / 物体名 の比": (heat(p) / heat(z["pilot224"][10:]).clamp(min=1e-9)),
               "SteerViT 24×24 (基準)": hs,
               "  SteerViT を 14×14 に粗く": F.interpolate(hs.view(-1, 1, 24, 24), size=(14, 14), mode="area").flatten(1)}
        for g in (14, 24, 28):
            cfg[f"正解を {g}×{g} マスに落とした上限"] = F.interpolate(gt[:, None].float(), size=(g, g), mode="area").flatten(1)
        maps = {k: upsample(v) for k, v in cfg.items()}
        res[c] = {k: pixel_metrics(v, gt, lab) for k, v in maps.items()}
        for t in per:
            per[t].append([pixel_metrics(upsample(heat(z[t][i:i + 1])), gt, lab)["pro"] for i in range(11)])
        # 欠陥の大きさ別: FPR 10% のしきい値での成分ごとの再現率
        for t, m in (("MiniPilot224", maps["MiniPilot 10 文 (基準)"]), ("MiniPilot448", maps["MiniPilot 448 (基準)"]), ("SteerViT", maps["SteerViT 24×24 (基準)"])):
            th = m[~gt][::7].quantile(0.9) if m[~gt][::7].numel() < 1.6e7 else m[~gt][::31].quantile(0.9)
            for i in range(len(ds)):
                n = int(lab[i].max())
                if n:
                    ar = torch.bincount(lab[i].flatten().long(), minlength=n + 1)[1:]
                    hit = torch.bincount(lab[i].flatten().long(), weights=(m[i] >= th).flatten().double(), minlength=n + 1)[1:]
                    sizes += [(t, float(q), float(h / q)) for q, h in zip(ar, hit)]
        # 画像単位: 正常 / 異常での presence と、画像間・画像内のばらつき
        y = gt.flatten(1).any(1).cpu()
        s = torch.stack([presence_score(q.float()) for q in p]).mean(0)
        pres.append((float(s[y].sigmoid().mean()), float(s[~y].sigmoid().mean()), float(s[y].mean() - s[~y].mean()), float(s[~y].std())))
    summary(res)
    print("\n文ごとの PRO (MiniPilot 224 / SteerViT)")
    for i, q in enumerate([*PROMPTS, "the {}."]):
        print(f"  {q:<36}{np.mean([r[i] for r in per['pilot224']]):6.1f}{np.mean([r[i] for r in per['steervit336']]):8.1f}")
    print("\n欠陥の大きさ別の再現率 (FPR 10%)、面積は 512×512 の画素数 (MiniPilot 224 の 1 マス = 1337、SteerViT = 455)")
    edges = [0, 150, 500, 1500, 5000, 1e9]
    for lo, hi in zip(edges, edges[1:]):
        v = {t: [h for u, q, h in sizes if u == t and lo <= q < hi] for t in ("MiniPilot224", "MiniPilot448", "SteerViT")}
        print(f"  {lo:>5.0f}–{hi:<11.0f} n={len(v['SteerViT']):<5}" + "".join(f"  {t} {np.mean(q) * 100:5.1f}" for t, q in v.items()))
    m = np.array(pres).mean(0)
    print(f"\npresence (異常の文): 異常画像 {m[0]:.2f}  正常画像 {m[1]:.2f}  平均の差 {m[2]:+.2f}  正常画像どうしの標準偏差 {m[3]:.2f} (ロジット)")
    return res


# ─── 特徴 ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def part_feature(a):
    pilot = Pilot(a.base_ckpt, a.omni_ckpt)
    res, raw = {}, torch.nn.ModuleDict()
    tf = D._full_img_transform(448)
    e = pilot.enc[448]

    def feats(x, kv, pad):
        pilot.base.img_size = 448
        out = {"DINOv3 の素の特徴": [], "GCA を通した特徴": [], "logit": []}
        npt = pilot.base.vision_model.trunk.num_prefix_tokens
        for q in x.split(32):
            q = q.to(DEV)
            low = e.coarse_lower(q)
            f, z = e.coarse_upper(low, kv.expand(len(q), -1, -1), None if pad is None else pad.expand(len(q), -1))
            out["GCA を通した特徴"].append(F.normalize(f.float(), dim=-1)), out["logit"].append(z)
            # GCA を外した同じ encoder (テキストなし)
            saved, e.gcas = e.gcas, {}
            try:
                out["DINOv3 の素の特徴"].append(F.normalize(e.upper(low, e.rope(e.coarse_xy), kv, pad).float(), dim=-1))
            finally:
                e.gcas = saved
        return {k: torch.cat(v) for k, v in out.items()}

    for c, ds, imgs, gt, lab, z in categories((448,)):
        name = c.replace("_", " ")
        kv, pad = e.encode_text([PROMPTS[0].format(name)])
        goods = sorted((Path(ROOT) / c / "train" / "good").glob("*.png"))
        pick = np.random.default_rng(0).choice(len(goods), 30, replace=False)
        with ThreadPoolExecutor(8) as ex:
            ref = torch.stack(list(ex.map(lambda i: tf(Image.open(goods[i]).convert("RGB")), pick)))
        fr, ft = feats(ref, kv, pad), feats(imgs[448], kv, pad)
        y, res[c] = gt.flatten(1).any(1), {}
        z1 = ft["logit"]
        res[c]["ヒートマップ (1 文)"] = {**pixel_metrics(upsample(z1.softmax(-1)), gt, lab), "img": auroc(z1.softmax(-1).amax(-1), y)}
        d = z1 - fr["logit"].mean(0)                                 # 同じ位置の正常画像の平均を引く
        res[c]["  ロジット − 正常の平均 (位置ごと)"] = {**pixel_metrics(upsample(d), gt, lab), "img": auroc(d.amax(-1), y)}
        for k in ("DINOv3 の素の特徴", "GCA を通した特徴"):
            bank = fr[k].flatten(0, 1)
            d = torch.stack([1 - (f @ bank.T).amax(-1) for f in ft[k]])
            res[c][f"{k}: 正常との距離"] = {**pixel_metrics(upsample(d), gt, lab), "img": auroc(d.amax(-1), y)}
    summary(res, ("auroc", "pro", "f1max", "img"))
    print("img = 画像単位の AUROC (マップの最大値)")
    return res


# ─── 学習データの言葉 ─────────────────────────────────────────────────────────

def part_words(a):
    raw = json.load(open(os.path.join(D.VG_ROOT, "region_descriptions.json"), encoding="utf-8"))
    texts = [r["phrase"].lower() for q in raw for r in q["regions"]]
    n_vg = len(texts)
    for n, f in (("refcoco", "refs(unc).p"), ("refcoco+", "refs(unc).p"), ("refcocog", "refs(umd).p")):
        p = os.path.join(os.path.dirname(D.REFCOCO_DIR), n, f)
        if os.path.exists(p):
            texts += [s["sent"].lower() for r in pickle.load(open(p, "rb")) for s in r["sentences"]]
    print(f"VG {n_vg:,} 文 + RefCOCO 系 {len(texts) - n_vg:,} 文")
    pats = {"anomaly / abnormal": r"\b(anomal\w*|abnormal\w*)\b", "defect / flaw / imperfection": r"\b(defect\w*|flaw\w*|imperfection\w*)\b",
            "damage": r"\bdamage\w*\b", "broken": r"\bbroken\b", "unusual": r"\bunusual\b", "scratch": r"\bscratch\w*\b",
            "crack": r"\bcrack(s|ed)?\b", "hole": r"\bholes?\b", "stain": r"\bstain\w*\b", "dirt / dirty": r"\b(dirt|dirty)\b",
            "missing": r"\bmissing\b", "bent": r"\bbent\b", "(比較) dog": r"\bdogs?\b", "(比較) number / letter": r"\b(numbers?|letters?)\b",
            "(比較) logo / writing": r"\b(logos?|writing)\b"}
    for k, p in pats.items():
        r = re.compile(p)
        n = [t for t in texts if r.search(t)]
        print(f"  {k:<30}{len(n):>8,}  ({len(n) / len(texts) * 1e4:6.2f} / 1 万文)   例: " + " | ".join(n[::max(1, len(n) // 3)][:3]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["image", "text", "feature", "words"], required=True)
    p.add_argument("--base-ckpt", default="./result/ckpts_minipilot_presence/best_model.pth")
    p.add_argument("--omni-ckpt", default="./result/ckpts_omni_img20_conv224/best_image.pth")
    a = p.parse_args()
    r = {"image": part_image, "text": part_text, "feature": part_feature, "words": part_words}[a.part](a)
    if r:
        json.dump(r, open(os.path.join(RES, f"diag_{a.part}.json"), "w"), indent=1, ensure_ascii=False)
