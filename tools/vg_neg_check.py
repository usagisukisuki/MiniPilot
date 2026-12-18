"""
vg_neg_check.py - VG の画像からネガ (写っていない COCO カテゴリ) を作るルールの誤り率を、COCO と同じ画像で測る

ルール (VG の情報だけを使う):
  1. 言及の除外: 物体名・領域の説明・QA (質問 + 答え) の単語 / 2 語に、カテゴリ名か同義語 (複数形含む) が出たら除く
  2. 共起フィルタ: VG で言及された COCO カテゴリ M について、max_{m∈M} P(c | m) < tau のカテゴリ c だけ残す
     (P は VG と重ならない COCO train2017 画像で数える)。M が空の画像は使わない
評価: VG∩COCO の画像で、残ったネガのうち COCO instances で実は写っているものの割合 (誤り率)。

使い方:
  bash tools/run_gpu0.sh tools/vg_neg_check.py
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict

import numpy as np

VG = "/data2/kato/dataset/vg"
COCO = "/data2/kato/dataset/coco/annotations"
OUT = "./analysis/vg_neg"

# COCO カテゴリ → 言及とみなす語 (単数形、小文字)。カテゴリ名自体は自動で入る
ALIASES = {
    "person": ["man", "woman", "people", "boy", "girl", "child", "kid", "player", "guy", "lady", "men", "women",
               "children", "skier", "surfer", "skateboarder", "snowboarder", "rider", "batter", "catcher", "pitcher",
               "umpire", "human", "baby", "adult", "pedestrian", "crowd", "spectator", "officer", "chef", "worker",
               "tourist", "passenger", "driver", "biker", "cyclist", "persons", "someone", "he", "she", "they"],
    "bicycle": ["bike", "cycle"],
    "motorcycle": ["motorbike", "scooter", "moped", "motor bike"],
    "airplane": ["plane", "jet", "aeroplane", "aircraft", "airliner", "jetliner"],
    "car": ["taxi", "suv", "van", "sedan", "cab", "jeep"],
    "bus": ["buses"],
    "train": ["locomotive", "railcar", "tram", "subway"],
    "truck": ["lorry", "pickup"],
    "boat": ["ship", "kayak", "canoe", "sailboat", "yacht", "ferry", "raft"],
    "traffic light": ["stoplight", "traffic signal", "signal light"],
    "fire hydrant": ["hydrant"],
    "stop sign": [],
    "parking meter": ["meter"],
    "bench": [],
    "bird": ["pigeon", "seagull", "gull", "duck", "goose", "parrot", "sparrow", "crow", "swan", "geese"],
    "cat": ["kitten", "kitty"],
    "dog": ["puppy", "pup"],
    "horse": ["pony", "foal"],
    "sheep": ["lamb", "ram"],
    "cow": ["cattle", "bull", "calf", "ox", "cows"],
    "elephant": [],
    "bear": [],
    "zebra": [],
    "giraffe": [],
    "backpack": ["back pack", "rucksack"],
    "umbrella": ["parasol"],
    "handbag": ["purse", "bag"],
    "tie": ["necktie"],
    "suitcase": ["luggage", "baggage"],
    "frisbee": [],
    "skis": ["ski"],
    "snowboard": [],
    "sports ball": ["ball", "football", "soccer ball", "baseball", "tennis ball", "basketball", "volleyball"],
    "kite": [],
    "baseball bat": ["bat"],
    "baseball glove": ["glove", "mitt"],
    "skateboard": ["skate board"],
    "surfboard": ["surf board", "board"],
    "tennis racket": ["racket", "racquet"],
    "bottle": [],
    "wine glass": ["glass", "wineglass"],
    "cup": ["mug"],
    "fork": [],
    "knife": ["knives"],
    "spoon": [],
    "bowl": [],
    "banana": [],
    "apple": [],
    "sandwich": ["sub", "burger", "hamburger"],
    "orange": [],
    "broccoli": [],
    "carrot": [],
    "hot dog": ["hotdog"],
    "pizza": [],
    "donut": ["doughnut"],
    "cake": ["cupcake"],
    "chair": ["seat", "stool"],
    "couch": ["sofa"],
    "potted plant": ["plant", "houseplant", "flower pot", "pot"],
    "bed": [],
    "dining table": ["table", "desk"],
    "toilet": [],
    "tv": ["television", "monitor", "screen", "tv screen"],
    "laptop": ["computer", "notebook"],
    "mouse": [],
    "remote": ["controller", "remote control"],
    "keyboard": [],
    "cell phone": ["phone", "cellphone", "smartphone", "mobile phone"],
    "microwave": [],
    "oven": ["stove"],
    "toaster": [],
    "sink": [],
    "refrigerator": ["fridge"],
    "book": [],
    "clock": [],
    "vase": [],
    "scissors": [],
    "teddy bear": ["stuffed animal", "teddy"],
    "hair drier": ["hair dryer", "hairdryer", "blow dryer"],
    "toothbrush": ["tooth brush"],
}


def sing(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def grams(text: str) -> set[str]:
    ws = [sing(w) for w in re.findall(r"[a-z]+", text.lower())]
    return set(ws) | {f"{a} {b}" for a, b in zip(ws, ws[1:])}


def main():
    os.makedirs(OUT, exist_ok=True)
    coco_imgs: dict[int, set[int]] = defaultdict(set)
    cats = None
    for split in ("train2017", "val2017"):
        d = json.load(open(os.path.join(COCO, f"instances_{split}.json")))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        for im in d["images"]:
            coco_imgs[im["id"]]
        for a in d["annotations"]:
            coco_imgs[a["image_id"]].add(a["category_id"])
        if split == "train2017":
            train_ids = {im["id"] for im in d["images"]}
    cid = sorted(cats)
    names = [cats[c] for c in cid]
    col = {c: i for i, c in enumerate(cid)}
    terms = []
    for n in names:
        al = [n] + ALIASES.get(n, [])
        t = {" ".join(sing(x) for x in w.split()) for w in al}
        terms.append(t)
    print(f"COCO: {len(coco_imgs)} images, {len(names)} categories", flush=True)

    meta = json.load(open(os.path.join(VG, "_meta", "image_data.json")))
    vg2coco = {m["image_id"]: m["coco_id"] for m in meta if m.get("coco_id")}
    vg_ids = [m["image_id"] for m in meta]
    print(f"VG: {len(vg_ids)} images, {len(vg2coco)} with coco_id", flush=True)

    # 共起: VG と重ならない COCO train2017 画像で P(c | m)
    in_vg = set(vg2coco.values())
    K = len(names)
    co = np.zeros((K, K))
    cnt = np.zeros(K)
    for im, cs in coco_imgs.items():
        if im in in_vg or im not in train_ids:
            continue
        v = np.zeros(K, bool)
        v[[col[c] for c in cs]] = True
        cnt += v
        co += np.outer(v, v)
    pcond = co / np.maximum(cnt[:, None], 1)       # pcond[m, c] = P(c | m)
    print(f"co-occurrence from {int((cnt > 0).sum())} cats, images={len([1 for im in coco_imgs if im not in in_vg and im in train_ids])}", flush=True)

    # VG の言及
    words: dict[int, set[str]] = defaultdict(set)
    for o in json.load(open(os.path.join(VG, "objects.json"))):
        g = words[o["image_id"]]
        for ob in o["objects"]:
            for n in ob.get("names", []):
                g |= grams(n)
    print("objects loaded", flush=True)
    for r in json.load(open(os.path.join(VG, "region_descriptions.json"))):
        for reg in r["regions"]:
            words[reg["image_id"]] |= grams(reg["phrase"])
    print("regions loaded", flush=True)
    for q in json.load(open(os.path.join(VG, "question_answers.json"))):
        for qa in q["qas"]:
            words[qa["image_id"]] |= grams(qa["question"] + " " + qa["answer"])
    print("qas loaded", flush=True)

    mention = {}
    for v in vg_ids:
        g = words.get(v, set())
        mention[v] = np.array([bool(t & g) for t in terms])

    taus = [1.0, 0.1, 0.05, 0.02, 0.01, 0.005, 0.0]
    res = []
    for tau in taus:
        n_neg = n_bad = n_img = 0
        per_cat_bad = np.zeros(K)
        per_cat_n = np.zeros(K)
        for v, c in vg2coco.items():
            m = mention[v]
            if not m.any():
                continue
            if tau >= 1.0:
                ok = ~m
            else:
                ok = ~m & (pcond[m].max(0) < tau) if tau > 0 else ~m & (pcond[m].max(0) <= 0)
            truth = np.zeros(K, bool)
            truth[[col[x] for x in coco_imgs.get(c, ())]] = True
            n_img += 1
            n_neg += int(ok.sum())
            n_bad += int((ok & truth).sum())
            per_cat_n += ok
            per_cat_bad += ok & truth
        rate = n_bad / max(n_neg, 1)
        worst = np.argsort(-per_cat_bad)[:5]
        res.append({"tau": tau, "images": n_img, "neg_per_img": n_neg / max(n_img, 1), "error_rate": rate,
                    "worst": [(names[i], int(per_cat_bad[i]), int(per_cat_n[i])) for i in worst]})
        print(f"tau={tau:<6} images={n_img}  neg/img={n_neg / max(n_img, 1):.1f}  error={rate * 100:.3f}%  "
              f"worst={res[-1]['worst']}", flush=True)
    # 言及の除外なし (ラベルにない = ネガ) の参考値: 物体名だけで判断
    json.dump(res, open(os.path.join(OUT, "error_rates.json"), "w"), indent=1)
    vg_only = sum(1 for v in vg_ids if v not in vg2coco and mention[v].any())
    print(f"VG-only images with some mention: {vg_only}", flush=True)


if __name__ == "__main__":
    main()
