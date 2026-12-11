"""mean ablation で AHP がほぼ変わらない (|dAHP_mean| < 0.5) ヘッドでも PA が落ちるかを見る。

使い方: python tools/pa_without_ahp.py [analysis/gca_heads_mean/summary.json]
"""
import json
import sys

p = sys.argv[1] if len(sys.argv) > 1 else "./analysis/gca_heads_mean/summary.json"
S = json.load(open(p))["models"]
for name, s in S.items():
    hs = [d for L in s["layers"].values() for d in L["heads"].values()]
    quiet = [d for d in hs if abs(d["dAHP_mean"]) < 0.5]
    loud = [d for d in hs if abs(d["dAHP_mean"]) >= 0.5]
    f = lambda xs: sum(d["dPA_mean"] for d in xs) / max(len(xs), 1)
    print(f"{name:<9} |dAHP|<0.5: {len(quiet):2d} heads, mean dPA {f(quiet):6.2f}, dPA<0 {sum(d['dPA_mean'] < 0 for d in quiet):2d}"
          f"  | others: {len(loud):2d} heads, mean dPA {f(loud):6.2f}")
