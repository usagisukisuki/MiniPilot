"""zero ablation と mean ablation の結果を並べて集計する。

zero: analysis/gca_heads/summary.json の dPA / dAHP (ヘッドの更新を 0 にする)
mean: analysis/gca_heads_mean/summary.json の dPA_mean / dAHP_mean (ヘッドの出力を全サンプルの位置ごとの平均に置き換える)
両者の差 (zero − mean) が、ヘッドの平均的な出力 (オフセット) を消したことによる影響。

使い方: python tools/compare_ablation.py [zero.json] [mean.json]
"""
import json
import sys

zp = sys.argv[1] if len(sys.argv) > 1 else "./analysis/gca_heads/summary.json"
mp = sys.argv[2] if len(sys.argv) > 2 else "./analysis/gca_heads_mean/summary.json"
Z, M = json.load(open(zp))["models"], json.load(open(mp))["models"]

print(f"{'model':<9} {'heads':>5} | {'zero: PA<0':>10} {'meanPA':>7} {'meanAHP':>8} | "
      f"{'mean: PA<0':>10} {'meanPA':>7} {'meanAHP':>8} {'|AHP|<0.5':>9} {'minAHP':>7}")
for name in M:
    if name not in Z:
        continue
    rows = []
    for b, L in M[name]["layers"].items():
        for h, d in L["heads"].items():
            z = Z[name]["layers"][b]["heads"][h]
            rows.append((int(b), int(h), z["dPA"], z["dAHP"], d["dPA_mean"], d["dAHP_mean"], d.get("spatial", 0), d["entropy"]))
    n = len(rows)
    zpa, zahp = [r[2] for r in rows], [r[3] for r in rows]
    mpa, mahp = [r[4] for r in rows], [r[5] for r in rows]
    print(f"{name:<9} {n:>5} | {sum(x < 0 for x in zpa):>10} {sum(zpa)/n:>7.2f} {sum(zahp)/n:>8.2f} | "
          f"{sum(x < 0 for x in mpa):>10} {sum(mpa)/n:>7.2f} {sum(mahp)/n:>8.2f} "
          f"{sum(abs(x) < 0.5 for x in mahp):>9} {min(mahp):>7.2f}")

for name in M:
    if name not in Z:
        continue
    print(f"\n== {name}: zero と mean の ΔPA / ΔAHP (mean で ΔAHP < -1.5 または zero との差が大きいヘッド)")
    print("block head  spatial entropy | zero dPA  dAHP | mean dPA  dAHP")
    for b, L in M[name]["layers"].items():
        for h, d in L["heads"].items():
            z = Z[name]["layers"][b]["heads"][h]
            if d["dAHP_mean"] < -1.5 or abs(z["dPA"] - d["dPA_mean"]) >= 2.0:
                print(f"{int(b):5d} {int(h):4d} {d.get('spatial', 0):7.2f} {d['entropy']:7.3f} | "
                      f"{z['dPA']:8.2f} {z['dAHP']:5.2f} | {d['dPA_mean']:8.2f} {d['dAHP_mean']:5.2f}")
