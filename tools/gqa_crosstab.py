"""analysis/gqa/per_sample.json を「曖昧さ (同じ text のオブジェクト数) × 面積」でクロス集計する。

使い方: python tools/gqa_crosstab.py [analysis/gqa/per_sample.json]
"""
import json
import sys

p = sys.argv[1] if len(sys.argv) > 1 else "./analysis/gqa/per_sample.json"
S = json.load(open(p))
models = [k for k in S[0] if isinstance(S[0][k], dict)]


def area_bin(a):
    return "<1%" if a < 0.01 else "1-5%" if a < 0.05 else "5-20%" if a < 0.2 else ">20%"


print(f"{'n_text':<8} {'area':<6} {'frac%':>6} " + " ".join(f"{m + ' PA':>12} {'AHP':>5}" for m in models))
for amb in ("1", "2+"):
    for ab in ("<1%", "1-5%", "5-20%", ">20%", "all"):
        rows = [s for s in S if ((s["n_text"] == 1) == (amb == "1")) and (ab == "all" or area_bin(s["area"]) == ab)]
        if not rows:
            continue
        line = f"{amb:<8} {ab:<6} {100 * len(rows) / len(S):6.1f} "
        line += " ".join(f"{100 * sum(r[m]['pa'] for r in rows) / len(rows):12.1f} "
                         f"{100 * sum(r[m]['ahp'] for r in rows) / len(rows):5.1f}" for m in models)
        print(line)
# 曖昧さがなく (n_name == 1)、面積 5% 以上のサンプル = RefCOCO に近い条件
rows = [s for s in S if s["n_name"] == 1 and s["area"] >= 0.05]
print(f"\nn_name == 1 かつ 面積 >= 5%: {len(rows)} 件 ({100 * len(rows) / len(S):.1f}%)  " +
      "  ".join(f"{m}: PA {100 * sum(r[m]['pa'] for r in rows) / len(rows):.1f} "
                f"AHP {100 * sum(r[m]['ahp'] for r in rows) / len(rows):.1f}" for m in models))
