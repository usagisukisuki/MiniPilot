"""
build_presence_index.py - text の「写っているか」(presence) 学習用の索引を作る

学習データ (steervit プリセットの train: RefCOCO/+/g, VG, DAM-LVIS, DAM-Mapillary) の各画像について、
ポジ (写っている) とネガ (写っていない) のカテゴリ名を集める。

  COCO の画像 (RefCOCO 系, DAM-LVIS, VG∩COCO)
    ポジ: COCO instances のカテゴリ + LVIS の注釈カテゴリ
    ネガ: COCO 80 のうち注釈がないもの + LVIS の neg_category_ids (人が不在を確認)
          VG∩COCO の画像は、さらに VG で言及されたカテゴリを除く
  VG だけの画像
    ポジ: VG の物体名に出る COCO カテゴリ
    ネガ: COCO 80 のうち、VG の物体名・領域の説明・QA で言及されず、言及されたカテゴリ M との
          共起 max_m P(c|m) < tau (既定 0.05) のもの (誤り率 0.047%, tools/vg_neg_check.py)
  Mapillary
    ポジ / ネガ: Vistas v2.0 panoptic の全ピクセル注釈で、下の MAP_VOCAB の名前ごとに有無
  ポジに出た名前はネガから除く。RefCOCO/+/g の val/test 画像と COCO val2017 の画像は学習に使わない。

表現のネガ用に、RefCOCO/+/g train の表現をカテゴリ (COCO) ごとに集める。
val: COCO val2017 の画像から、ポジ名 1・ネガ名 1・ネガ表現 1 を固定で作る (--n-val 枚)。

出力 (--out): vocab.json, train.json ([path, [pos ids], [neg ids]]), expr.json ({coco 名: [表現]}), val.json

使い方:
  bash tools/run_gpu0.sh tools/build_presence_index.py
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from vg_neg_check import ALIASES, grams, sing  # noqa: E402

LVIS = "/data2/kato/dataset/lvis/annotations"

# Mapillary の名前 → その名前に入る Vistas カテゴリ名の接頭辞
MAP_VOCAB = {
    "person": ["human--person", "human--rider"],
    "cyclist": ["human--rider--bicyclist"],
    "motorcyclist": ["human--rider--motorcyclist"],
    "bird": ["animal--bird"],
    "car": ["object--vehicle--car"],
    "bus": ["object--vehicle--bus"],
    "truck": ["object--vehicle--truck"],
    "motorcycle": ["object--vehicle--motorcycle"],
    "bicycle": ["object--vehicle--bicycle"],
    "boat": ["object--vehicle--boat"],
    "train": ["object--vehicle--on-rails"],
    "trailer": ["object--vehicle--trailer"],
    "traffic light": ["object--traffic-light"],
    "traffic sign": ["object--traffic-sign"],
    "street light": ["object--street-light"],
    "pole": ["object--support--pole", "object--support--utility-pole"],
    "trash can": ["object--trash-can"],
    "bench": ["object--bench"],
    "fire hydrant": ["object--fire-hydrant"],
    "mailbox": ["object--mailbox"],
    "bike rack": ["object--bike-rack"],
    "manhole": ["object--manhole"],
    "banner": ["object--banner"],
    "traffic cone": ["object--traffic-cone"],
    "parking meter": ["object--parking-meter"],
    "phone booth": ["object--phone-booth"],
}


def lvis_name(n: str) -> str:
    return re.sub(r"\s*\(.*?\)", "", n.replace("_", " ")).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="./result/presence_index")
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--n-val", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    vocab: list[str] = []
    vid: dict[str, int] = {}

    def V(n: str) -> int:
        if n not in vid:
            vid[n] = len(vocab)
            vocab.append(n)
        return vid[n]

    # ── COCO ──
    coco_cats, coco_pos, coco_split = None, defaultdict(set), {}
    for split in ("train2017", "val2017"):
        d = json.load(open(os.path.join(D.COCO_ROOT, "annotations", f"instances_{split}.json")))
        coco_cats = {c["id"]: c["name"] for c in d["categories"]}
        for im in d["images"]:
            coco_split[im["id"]] = split
        for a in d["annotations"]:
            coco_pos[a["image_id"]].add(coco_cats[a["category_id"]])
    coco_names = [coco_cats[c] for c in sorted(coco_cats)]
    terms = [{" ".join(sing(x) for x in w.split()) for w in [n] + ALIASES.get(n, [])} for n in coco_names]
    excluded = D._refcoco_eval_image_ids(D.COCO_ROOT) | {i for i, s in coco_split.items() if s == "val2017"}
    print(f"COCO: {len(coco_split)} images  excluded (refcoco eval + val2017): {len(excluded)}", flush=True)

    # ── LVIS ──
    lv_pos, lv_neg = defaultdict(set), defaultdict(set)
    for f in ("lvis_v1_train.json", "lvis_v1_val.json"):
        d = json.load(open(os.path.join(LVIS, f)))
        names = {c["id"]: lvis_name(c["name"]) for c in d["categories"]}
        cnt = defaultdict(int)
        for n in names.values():
            cnt[n] += 1
        names = {k: n for k, n in names.items() if cnt[n] == 1}      # 括弧を外して重なる名前は使わない
        for im in d["images"]:
            lv_neg[im["id"]] |= {names[c] for c in im.get("neg_category_ids", []) if c in names}
        for a in d["annotations"]:
            if a["category_id"] in names:
                lv_pos[a["image_id"]].add(names[a["category_id"]])
        print(f"LVIS {f}: {len(d['images'])} images", flush=True)
        del d

    # ── VG ──
    meta = json.load(open(os.path.join(D.VG_ROOT, "_meta", "image_data.json")))
    vg2coco = {m["image_id"]: m["coco_id"] for m in meta if m.get("coco_id")}
    obj_words, all_words = defaultdict(set), defaultdict(set)
    for o in json.load(open(os.path.join(D.VG_ROOT, "objects.json"))):
        for ob in o["objects"]:
            for n in ob.get("names", []):
                g = grams(n)
                obj_words[o["image_id"]] |= g
                all_words[o["image_id"]] |= g
    for r in json.load(open(os.path.join(D.VG_ROOT, "region_descriptions.json"))):
        for reg in r["regions"]:
            all_words[reg["image_id"]] |= grams(reg["phrase"])
    for q in json.load(open(os.path.join(D.VG_ROOT, "question_answers.json"))):
        for qa in q["qas"]:
            all_words[qa["image_id"]] |= grams(qa["question"] + " " + qa["answer"])
    print("VG text loaded", flush=True)

    # 共起 P(c|m): VG と重ならない COCO train2017
    in_vg = set(vg2coco.values())
    K = len(coco_names)
    col = {n: i for i, n in enumerate(coco_names)}
    co, cnt = np.zeros((K, K)), np.zeros(K)
    for im, s in coco_split.items():
        if s != "train2017" or im in in_vg:
            continue
        v = np.zeros(K, bool)
        v[[col[n] for n in coco_pos.get(im, ())]] = True
        cnt += v
        co += np.outer(v, v)
    pcond = co / np.maximum(cnt[:, None], 1)

    def mentioned(words: set[str]) -> np.ndarray:
        return np.array([bool(t & words) for t in terms])

    # ── Mapillary ──
    pj = json.load(open(os.path.join(D.MAPILLARY_ROOT, "training", "v2.0", "panoptic", "panoptic_2020.json")))
    mcat = {c["id"]: c["name"] for c in pj["categories"]}
    for n, prefs in MAP_VOCAB.items():
        hit = [c for c in mcat.values() if any(c.startswith(pf) for pf in prefs)]
        assert hit, f"Mapillary にない名前: {n}"      # ないと全画像でネガになる
        print(f"  mapillary '{n}': {hit}", flush=True)
    mfile = {im["id"]: os.path.splitext(im["file_name"])[0] for im in pj["images"]}
    map_present: dict[str, set[str]] = {}
    for a in pj["annotations"]:
        cs = {mcat[s["category_id"]] for s in a["segments_info"]}
        map_present[mfile[a["image_id"]]] = {n for n, prefs in MAP_VOCAB.items()
                                             if any(c.startswith(pf) for c in cs for pf in prefs)}
    del pj

    # ── 学習画像 ──
    train_ds = [D.RefCOCOLocalDataset(refcoco_dir=d, split="train") for d in
                (D.REFCOCO_DIR, D.REFCOCO_PLUS_DIR, D.REFCOCOG_DIR)]
    train_ds += [D.VGRegionDataset(split="train"), D.DAMDataset(source="LVIS", split="train"),
                 D.DAMDataset(source="Mapillary", split="train")]
    paths = sorted({s["img_path"] for d in train_ds for s in d.samples})
    del train_ds
    print(f"train images: {len(paths)}", flush=True)

    vg_dir = os.path.abspath(D.VG_ROOT)
    map_dir = os.path.abspath(D.MAPILLARY_ROOT)
    stats = defaultdict(lambda: [0, 0, 0])      # kind → [images, pos, neg]
    out = []
    for pth in paths:
        ap = os.path.abspath(pth)
        stem = os.path.splitext(os.path.basename(ap))[0]
        pos, neg = set(), set()
        if ap.startswith(map_dir):
            kind = "mapillary"
            pres = map_present.get(stem)
            if pres is None:
                continue
            pos = set(pres)
            neg = set(MAP_VOCAB) - pres
        else:
            if ap.startswith(vg_dir):
                vgid = int(stem)
                cid = vg2coco.get(vgid)
                words = all_words.get(vgid, set())
            else:
                vgid, cid, words = None, int(re.findall(r"\d+", stem)[-1]), set()
            if cid is not None:
                if cid in excluded:
                    continue
                kind = "vg_coco" if vgid is not None else "coco"
                pos = set(coco_pos.get(cid, ())) | lv_pos.get(cid, set())
                neg = (set(coco_names) - set(coco_pos.get(cid, ()))) | lv_neg.get(cid, set())
                if vgid is not None:
                    m = mentioned(words)
                    neg -= {coco_names[i] for i in np.flatnonzero(m)}
            else:
                kind = "vg_only"
                m = mentioned(words)
                if not m.any():
                    continue
                pos = {coco_names[i] for i in np.flatnonzero(mentioned(obj_words.get(vgid, set())))}
                ok = ~m & (pcond[m].max(0) < args.tau)
                neg = {coco_names[i] for i in np.flatnonzero(ok)}
        neg -= pos
        if not neg and not pos:
            continue
        out.append([pth, sorted(V(n) for n in pos), sorted(V(n) for n in neg)])
        st = stats[kind]
        st[0] += 1
        st[1] += len(pos)
        st[2] += len(neg)
    for k, (n, a, b) in stats.items():
        print(f"  {k:<10} images={n:<7} pos/img={a / max(n, 1):.1f}  neg/img={b / max(n, 1):.1f}", flush=True)

    # ── 表現のプール (RefCOCO/+/g train) ──
    expr = defaultdict(set)
    for dname, fn in ((D.REFCOCO_DIR, "refs(unc).p"), (D.REFCOCO_PLUS_DIR, "refs(unc).p"),
                      (D.REFCOCOG_DIR, "refs(umd).p")):
        for ref in pickle.load(open(os.path.join(dname, fn), "rb")):
            if ref["split"] == "train":
                name = coco_cats[ref["category_id"]]
                t = terms[coco_names.index(name)]
                for s in ref["sentences"]:
                    # 位置だけの表現 ("left one") は画像内の別の物を指せるので、カテゴリの語を含むものだけ
                    if t & grams(s["sent"]):
                        expr[name].add(s["sent"].strip())
    expr = {k: sorted(v) for k, v in expr.items()}
    print(f"expressions: {sum(len(v) for v in expr.values())} over {len(expr)} categories", flush=True)

    # ── val: COCO val2017 ──
    val = []
    ids = sorted(i for i, s in coco_split.items() if s == "val2017" and coco_pos.get(i))
    rng.shuffle(ids)
    for cid in ids:
        pos = set(coco_pos[cid]) | lv_pos.get(cid, set())
        neg_c = sorted(set(coco_names) - pos)
        neg_n = sorted(((set(coco_names) - set(coco_pos[cid])) | lv_neg.get(cid, set())) - pos)
        neg_e = [c for c in neg_c if c in expr]
        if not neg_n or not neg_e:
            continue
        path = os.path.join(D.COCO_ROOT, "val2017", f"{cid:012d}.jpg")
        val.append([path, rng.choice(sorted(coco_pos[cid])), 1, "name"])
        val.append([path, rng.choice(neg_n), 0, "name"])
        val.append([path, rng.choice(expr[rng.choice(neg_e)]), 0, "expr"])
        if len(val) >= 3 * args.n_val:
            break

    json.dump(vocab, open(os.path.join(args.out, "vocab.json"), "w"))
    json.dump(out, open(os.path.join(args.out, "train.json"), "w"))
    json.dump(expr, open(os.path.join(args.out, "expr.json"), "w"))
    json.dump(val, open(os.path.join(args.out, "val.json"), "w"), indent=0)
    print(f"saved {args.out}: vocab={len(vocab)}  train images={len(out)}  val items={len(val)}", flush=True)
    for e in out[:: max(1, len(out) // 6)][:6]:
        print("  example:", e[0], "pos:", [vocab[i] for i in e[1]][:6], "neg:", [vocab[i] for i in e[2]][:6])


if __name__ == "__main__":
    main()
