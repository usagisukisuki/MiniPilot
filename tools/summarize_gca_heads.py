"""analysis/gca_heads/summary.json をモデルごとに集計する (ablation の分布、位置語ヘッド、働いていないヘッド)。

使い方: python tools/summarize_gca_heads.py [summary.json]
"""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "./analysis/gca_heads/summary.json"
s = json.load(open(path))
print(f"{'model':<10} {'heads':>5} {'dPA<0':>6} {'meanPA':>7} {'meanAHP':>8} {'sumAHP':>7} {'AHP<-1.5':>8} "
      f"{'|AHP|<0.5':>9} {'minAHP':>7} {'spat>1.35':>9} {'spat>1.35&AHP<-1.5':>18} {'ent<0.3':>7}")
for name, m in s["models"].items():
    hs = [(int(b), int(h), d) for b, L in m["layers"].items() for h, d in L["heads"].items()]
    n = len(hs)
    dpa = [d["dPA"] for _, _, d in hs]
    dahp = [d["dAHP"] for _, _, d in hs]
    sp = [(b, h, d) for b, h, d in hs if d["spatial"] > 1.35]
    sp_imp = [(b, h) for b, h, d in sp if d["dAHP"] < -1.5]
    dead = [(b, h) for b, h, d in hs if d["entropy"] < 0.3]
    print(f"{name:<10} {n:>5} {sum(x < 0 for x in dpa):>6} {sum(dpa)/n:>7.2f} {sum(dahp)/n:>8.2f} {sum(dahp):>7.1f} "
          f"{sum(x < -1.5 for x in dahp):>8} {sum(abs(x) < 0.5 for x in dahp):>9} {min(dahp):>7.2f} "
          f"{len(sp):>9} {len(sp_imp):>18} {len(dead):>7}")
    print(f"    spatial heads (>1.35): {[(b, h, round(d['spatial'], 2), round(d['dAHP'], 2)) for b, h, d in sp]}")
    print(f"    entropy<0.3: {dead}")
