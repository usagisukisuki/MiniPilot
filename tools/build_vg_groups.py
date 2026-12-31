"""
build_vg_groups.py - VG の領域の説明文から「同じ意味の領域」のグループを作る (画像プロンプトの学習用)

使うのは元の MiniPilot と同じ VG の領域 (dataset.VGRegionDataset の条件: 面積 32² 以上、辺 16 以上、画像 ID 順で後ろ 5% が val)。
説明文 → (修飾語の集合, 名詞):
  "a red wooden chair on the floor" → 最初の前置詞より前だけを使う → ({red, wooden}, chair)
  "the tire is black"               → ({black}, tire)
  修飾語は下の表 (色・素材・模様・状態) にあるものだけ。表にない語が混ざる文、動詞を含む文は使わない。
グループ = (修飾語, 名詞)。修飾語なしの説明は「書かれていないだけ」かもしれないので、修飾語つきのグループの不正解には使わない。

出力 <out>/groups.npz, groups.json と集計。
使い方: python tools/build_vg_groups.py --out /data2/kato/dataset/vg_groups
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

ATTR = {
    "色": "red blue green yellow orange purple pink brown black white gray grey silver gold golden tan beige maroon teal blonde blond",
    "素材": "wooden wood metal metallic brick stone concrete plastic glass leather cement steel marble tiled tile wicker denim rubber paper cardboard ceramic chrome iron",
    "模様": "striped plaid checkered floral spotted patterned polka-dot dotted printed",
    "状態": "broken cracked rusty rusted dirty clean wet dry torn worn old new open closed empty full bare leafless melted burnt burned peeling faded "
           "wrinkled folded chipped damaged stained scratched bent sliced cut dead lit snowy muddy cloudy dusty weathered shiny ripe rotten",
}
KIND = {w: k for k, ws in ATTR.items() for w in ws.split()}
SAME = {"grey": "gray", "wood": "wooden", "metallic": "metal", "golden": "gold", "blond": "blonde", "rusted": "rusty", "burned": "burnt", "tiled": "tile"}
PREP = set("on in of with at by near behind under above over next beside between from for to against inside outside around along through "
           "across below beneath during into onto and that which who while has have having".split())
DROP = set("a an the this that these those some his her its their my is are was were be very there it two three four several many one".split())
BADNOUN = set("part side front back top bottom edge corner picture photo image scene view area piece section group pair lot bunch color "
              "colored background foreground object thing something item spot kind type set number row end".split()) - {"spot"}


def parse(s, plural):
    """説明文 → (修飾語, 名詞, 前置詞の後の最初の語のかたまり) / None。"""
    w = re.findall(r"[a-z][a-z\-]*", s.lower())
    cop = next((i for i, x in enumerate(w) if x in ("is", "are")), None)
    p = next((i for i, x in enumerate(w) if x in PREP), len(w))
    prep = w[p] if p < len(w) else ""
    if cop is not None and cop < p:                                # 名詞 is 修飾語 (文がそこで終わるものだけ)
        if p < len(w):
            return None
        head, tail = [x for x in w[:cop] if x not in DROP], [x for x in w[cop + 1:] if x not in DROP]
        if not tail or any(x not in KIND for x in tail) or not head:
            return None
        w = tail + head
    else:
        w = [x for x in w[:p] if x not in DROP]
    if not 1 <= len(w) <= 4:
        return None
    n = plural.get(w[-1], w[-1])
    if n in KIND and n not in ("glass", "tile", "wood", "paper", "metal", "brick", "stone", "concrete") or n in BADNOUN or len(n) < 3:
        return None
    if any(x not in KIND for x in w[:-1]):
        return None                                                # 表にない修飾語・動詞・複合語
    return tuple(sorted({SAME.get(x, x) for x in w[:-1]})), n, prep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vg-root", default="/data2/kato/dataset/vg")
    p.add_argument("--out", default="/data2/kato/dataset/vg_groups")
    p.add_argument("--min-images", type=int, default=20, help="これより少ない画像にしかないグループは使わない")
    a = p.parse_args()
    raw = json.load(open(os.path.join(a.vg_root, "region_descriptions.json"), encoding="utf-8"))
    raw.sort(key=lambda x: x["id"])
    n_val = max(1, int(len(raw) * 0.05))
    vocab = Counter(w for e in raw for r in e["regions"] for w in re.findall(r"[a-z]+", r["phrase"].lower()))
    plural = {}
    for w, c in vocab.items():                                     # 複数形 → 単数形 (単数形が語彙にあるときだけ)
        for suf, rep in (("ies", "y"), ("ves", "f"), ("es", ""), ("s", "")):
            q = w[:-len(suf)] + rep
            if w.endswith(suf) and not w.endswith("ss") and len(q) >= 3 and vocab.get(q, 0) > 0.05 * c and vocab.get(q, 0) >= 10:
                plural[w] = q
    plural |= {"men": "man", "women": "woman", "people": "person", "children": "child", "leaves": "leaf", "tires": "tire"}
    rows, cnt = [], Counter()
    for k, e in enumerate(raw):
        val = k >= len(raw) - n_val
        for r in e["regions"]:
            cnt["全領域"] += 1
            if r["width"] * r["height"] < 1024 or min(r["width"], r["height"]) < 16:
                continue
            cnt["大きさの条件を満たす"] += 1
            q = parse(r["phrase"], plural)
            if q is None:
                continue
            cnt["文を分けられた"] += 1
            rows.append((e["id"], val, q[0], q[1], q[2], r["x"], r["y"], r["width"], r["height"], r["region_id"]))
    im = defaultdict(set)
    for r in rows:
        if not r[1]:
            im[(r[2], r[3])].add(r[0])
    keep = sorted((g for g, s in im.items() if len(s) >= a.min_images), key=lambda g: (-len(im[g]), g))
    gid = {g: i for i, g in enumerate(keep)}
    rows = [r for r in rows if (r[2], r[3]) in gid]
    cnt["グループに入った"] = len(rows)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "groups.npz"), image_id=np.array([r[0] for r in rows]), val=np.array([r[1] for r in rows]),
             group=np.array([gid[(r[2], r[3])] for r in rows]), bbox=np.array([r[5:9] for r in rows], np.float32),
             region_id=np.array([r[9] for r in rows]))
    of = defaultdict(Counter)                                      # 名詞ごとに、後ろに続く前置詞
    for r in rows:
        of[r[3]][r[4]] += 1
    json.dump([{"mods": g[0], "noun": g[1], "kinds": sorted({KIND[m] for m in g[0]}), "images": len(im[g])} for g in keep],
              open(os.path.join(a.out, "groups.json"), "w"), ensure_ascii=False)
    for k, v in cnt.items():
        print(f"{k}: {v:,}")
    ng = np.bincount([gid[(r[2], r[3])] for r in rows], minlength=len(keep))
    for k in ("修飾語なし", *ATTR, "2 種類以上の修飾語"):
        s = [i for i, g in enumerate(keep) if (not g[0] if k == "修飾語なし" else len(g[0]) > 1 if k.startswith("2") else len(g[0]) == 1 and KIND[g[0][0]] == k)]
        print(f"\n{k}: グループ {len(s):,}  領域 {ng[s].sum():,}  例: " + ", ".join(f"{' '.join(keep[i][0] + (keep[i][1],))} {len(im[keep[i]])}" for i in s[:25]))
    noun = [g[1] for g in keep if not g[0]]
    part = [(n, (of[n]["of"] + of[n]["on"]) / sum(of[n].values())) for n in noun]
    print("\n名詞 (画像の多い順 200):", ", ".join(noun[:200]))
    print("\n'of / on' が続きやすい名詞 (部分の候補):", ", ".join(f"{n} {f:.2f}" for n, f in sorted((x for x in part if x[1] > 0.45), key=lambda x: noun.index(x[0]))[:120]))
    # 確かな不正解: 同じ画像に、同じ名詞で色が違う領域がある組
    byim = defaultdict(set)
    for r in rows:
        c = tuple(m for m in r[2] if KIND[m] == "色")
        if len(c) == 1:
            byim[(r[0], r[3])].add(c[0])
    print("\n同じ画像に同じ名詞で違う色の領域がある (画像, 名詞) の組:", f"{sum(len(v) > 1 for v in byim.values()):,}")
    d = [(" ".join(g[0] + (g[1],)), len(im[g])) for g in keep if g[1] in ("crack", "hole", "scratch", "stain", "dent", "rust", "dirt", "tear", "graffiti", "shadow", "reflection")
         or set(g[0]) & set("broken cracked rusty torn chipped damaged stained scratched bent peeling burnt".split())]
    print("\n傷・状態に関するグループ:", d[:60])


if __name__ == "__main__":
    main()
