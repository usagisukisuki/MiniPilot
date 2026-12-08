"""best_model の評価ログ (test_log_best_model_*.json) から README の表の行 (PA / AHP / PA_wrong) を出す。

使い方: python tools/print_eval_row.py <ckpt_dir> [<ckpt_dir> ...]
"""
import glob
import json
import os
import sys

COLS = [("refcoco", "val"), ("refcoco", "testA"), ("refcoco", "testB"),
        ("refcoco+", "val"), ("refcoco+", "testA"), ("refcoco+", "testB"),
        ("refcocog", "val"), ("vg", "val"), ("gqa", "val")]

for d in sys.argv[1:]:
    res = {}
    for ds in {c[0] for c in COLS}:
        fs = sorted(glob.glob(os.path.join(d, "logs", f"test_log_best_model_{ds}_*.json")))
        if fs:
            res[ds] = json.load(open(fs[-1]))["results"]
    print(f"== {d}")
    for key in ("pa", "ahp", "pa_wrong"):
        vals = []
        for ds, sp in COLS:
            r = res.get(ds, {}).get(sp, {}).get("TinySteerViT", {})
            vals.append(f"{r[key] * 100:.3f}" if key in r else "-")
        print(f"  {key:<8} " + " | ".join(vals))
