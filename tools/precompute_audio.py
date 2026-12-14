"""
precompute_audio.py - audio prompt 学習用のキャッシュを FSD50K と VP キャッシュ (COCO / LVIS) から作る

audio prompt タスク: 音声クリップで示したカテゴリの物体を、画像のヒートマップで示す (visual prompt の参照が音になったもの)。
音と画像は同時に録られたものではなく、カテゴリだけでつなぐ。

--stage index:
  クリップ: tools/audio_class_map.json で FSD50K のラベルを画像カテゴリに対応させる。クリップの末端ラベル
            (AudioSet オントロジーで、クリップ内の他のラベルの祖先でないもの) から ignore を除いたものが
            1 つ以上あり、すべて同じカテゴリに対応するクリップだけを使う。
            train = dev.csv の train、val = dev.csv の val (best_model の選択)、eval = eval.csv (最終評価)
  target : VP キャッシュの target のうち、そのカテゴリのもの (train は train、val / eval は val)。
           train / val / eval のいずれかでクリップが MIN_CLIPS 本未満、または target が MIN_TARGETS 未満の
           カテゴリは使わない。
--stage tok:
  クリップごとに凍結した EfficientAT mn10_as (AudioSet で学習済み) の最終層の特徴マップ (960, 4, T/32) を
  周波数方向に平均して (T/32, 960) のトークン列にする。32 kHz・hop 10 ms なので 1 秒 ≈ 3.1 トークン。
  先頭 MAX_SEC 秒まで (最大 MAX_TOK トークン)。前処理は EfficientAT の AugmentMelSTFT (eval) と同じ式で、
  torchaudio を使わずに計算する (この環境の torchaudio は torch と版が合わず読み込めないため)。

出力 (<out>/):
  categories.json   [{"key": "coco:dog", "source": "coco", "cat_id": 18, "name": "dog"}, ...] (index = カテゴリ番号)
  clips.json        [{"fname": "64760", "split": "train", "cat": 3}, ...] (index = tok.dat の行)
  targets_{train,val}.npz  src (0 = coco, 1 = lvis), idx (VP キャッシュの target index), cat
  tok.dat           (N, MAX_TOK, 960) float16、tok_len.npy (N,) int16
  meta.json

使い方:
  python tools/precompute_audio.py --stage index --out /data2/kato/dataset/ap_cache_fsd50k
  bash tools/run_gpu0.sh tools/precompute_audio.py --stage tok --out /data2/kato/dataset/ap_cache_fsd50k
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import types
from collections import Counter, defaultdict

import numpy as np

FSD_ROOT = "/data2/kato/dataset/fsd50k"
ONTOLOGY = "/data2/kato/dataset/audioset_ontology/ontology.json"
EFFAT_ROOT = "/data2/kato/EfficientAT"
MN10_CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "pretrained_weights", "mn10_as_mAP_471.pt")
SOURCES = {"coco": "/data2/kato/dataset/vp_cache_coco", "lvis": "/data2/kato/dataset/vp_cache_lvis"}
MIN_CLIPS = {"train": 20, "val": 3, "eval": 5}
MIN_TARGETS = {"train": 50, "val": 5}
SR, MAX_SEC = 32000, 10
MAX_TOK = 32
D_TOK = 960


# ─── index ─────────────────────────────────────────────────────────────────────

def _descendants(ontology: list) -> dict[str, set]:
    child = {o["id"]: o["child_ids"] for o in ontology}
    memo: dict[str, set] = {}

    def go(m):
        if m not in memo:
            memo[m] = set()
            for c in child.get(m, []):
                memo[m] |= {c} | go(c)
        return memo[m]

    return {m: go(m) for m in child}


def _read_gt(name: str) -> list[dict]:
    with open(os.path.join(FSD_ROOT, "FSD50K.ground_truth", name)) as f:
        return list(csv.DictReader(f))


def stage_index(args):
    cmap = json.load(open(args.class_map))
    label2key = {lab: key for key, labs in cmap["map"].items() for lab in labs}
    ignore = set(cmap["ignore"])
    voc = {r[2]: r[1] for r in csv.reader(open(os.path.join(FSD_ROOT, "FSD50K.ground_truth", "vocabulary.csv")))}
    unknown = (set(label2key) | ignore) - set(voc.values())
    assert not unknown, f"vocabulary にないラベル: {sorted(unknown)}"
    desc = _descendants(json.load(open(ONTOLOGY)))

    rows = [dict(r, split=r["split"]) for r in _read_gt("dev.csv")] + \
           [dict(r, split="eval") for r in _read_gt("eval.csv")]
    clips, why = [], Counter()
    for r in rows:
        mids = r["mids"].split(",")
        labs = dict(zip(mids, r["labels"].split(",")))
        leaves = [labs[m] for m in mids if not (desc.get(m, set()) & set(mids))]
        leaves = [lab for lab in leaves if lab not in ignore]
        keys = {label2key.get(lab) for lab in leaves}
        if not leaves:
            why["汎用ラベルだけ"] += 1
        elif None in keys:
            why["対応しない音を含む"] += 1
        elif len(keys) > 1:
            why["複数カテゴリ"] += 1
        else:
            clips.append({"fname": r["fname"], "split": r["split"], "key": keys.pop()})
    print(f"クリップ {len(rows):,} → 使う {len(clips):,}  除外: {dict(why)}", flush=True)

    # VP キャッシュの target をカテゴリごとに集める
    targets = {sp: defaultdict(list) for sp in ("train", "val")}
    cat_info = {}
    for si, (src, root) in enumerate(SOURCES.items()):
        name2id = {v: int(k) for k, v in json.load(open(os.path.join(root, "categories.json"))).items()}
        for key in cmap["map"]:
            s, n = key.split(":", 1)
            if s == src:
                assert n in name2id, f"{key} が {root}/categories.json にない"
                cat_info[key] = (src, name2id[n], n)
        for sp in targets:
            t_cat = np.load(os.path.join(root, sp, "targets.npz"))["cat_id"]
            for key, (s, cid, _) in cat_info.items():
                if s == src:
                    targets[sp][key] = [(si, int(i)) for i in np.flatnonzero(t_cat == cid)]

    n_clip = {sp: Counter(c["key"] for c in clips if c["split"] == sp) for sp in MIN_CLIPS}
    keep = [k for k in cmap["map"]
            if all(n_clip[sp][k] >= MIN_CLIPS[sp] for sp in MIN_CLIPS)
            and all(len(targets[sp][k]) >= MIN_TARGETS[sp] for sp in MIN_TARGETS)]
    print(f"カテゴリ {len(cmap['map'])} → 使う {len(keep)}", flush=True)
    print(f"  {'category':32s} {'clip tr':>8s} {'val':>5s} {'eval':>5s} {'tgt tr':>8s} {'val':>6s}")
    for k in cmap["map"]:
        mark = "" if k in keep else "  (除外)"
        print(f"  {k:32s} {n_clip['train'][k]:8d} {n_clip['val'][k]:5d} {n_clip['eval'][k]:5d} "
              f"{len(targets['train'][k]):8d} {len(targets['val'][k]):6d}{mark}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    kid = {k: i for i, k in enumerate(keep)}
    json.dump([{"key": k, "source": cat_info[k][0], "cat_id": cat_info[k][1], "name": cat_info[k][2]} for k in keep],
              open(os.path.join(args.out, "categories.json"), "w"), indent=1)
    out_clips = [{"fname": c["fname"], "split": c["split"], "cat": kid[c["key"]]} for c in clips if c["key"] in kid]
    json.dump(out_clips, open(os.path.join(args.out, "clips.json"), "w"))
    for sp in targets:
        tt = [(si, i, kid[k]) for k in keep for si, i in targets[sp][k]]
        np.savez(os.path.join(args.out, f"targets_{sp}.npz"), src=np.array([t[0] for t in tt], dtype=np.int8),
                 idx=np.array([t[1] for t in tt], dtype=np.int64), cat=np.array([t[2] for t in tt], dtype=np.int16))
    sp_n = Counter(c["split"] for c in out_clips)
    print(f"clips: {dict(sp_n)}  targets: train={sum(len(targets['train'][k]) for k in keep):,} "
          f"val={sum(len(targets['val'][k]) for k in keep):,}", flush=True)


# ─── tok ───────────────────────────────────────────────────────────────────────

def _kaldi_mel_banks(n_mels: int, n_fft: int, sr: int, fmin: float, fmax: float) -> np.ndarray:
    """torchaudio.compliance.kaldi.get_mel_banks (vtln_warp_factor=1.0) と同じ三角フィルタ → (n_mels, n_fft//2 + 1)。
    最後の列は 0 (EfficientAT と同じく右に 1 列足す)。"""
    def mel(f):
        return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    n_bins = n_fft // 2
    lo, hi = mel(fmin), mel(fmax)
    delta = (hi - lo) / (n_mels + 1)
    m = mel(sr / n_fft * np.arange(n_bins))[None, :]
    i = np.arange(n_mels)[:, None]
    left, center, right = lo + i * delta, lo + (i + 1) * delta, lo + (i + 2) * delta
    up, down = (m - left) / (center - left), (right - m) / (right - center)
    banks = np.maximum(0.0, np.minimum(up, down))
    return np.pad(banks, ((0, 0), (0, 1))).astype(np.float32)


class MelEval:
    """EfficientAT の AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320, n_fft=1024) の eval 時と同じ。"""

    def __init__(self, device):
        import torch
        self.torch = torch
        self.n_fft, self.hop, self.win = 1024, 320, 800
        self.window = torch.hann_window(self.win, periodic=False, device=device)
        self.pre = torch.tensor([[[-0.97, 1.0]]], device=device)
        fmax = SR // 2 - 2000 // 2
        self.banks = torch.from_numpy(_kaldi_mel_banks(128, self.n_fft, SR, 0.0, fmax)).to(device)

    def __call__(self, x):
        torch = self.torch
        x = torch.nn.functional.conv1d(x.unsqueeze(1), self.pre).squeeze(1)
        x = torch.stft(x, self.n_fft, hop_length=self.hop, win_length=self.win, center=True, normalized=False,
                       window=self.window, return_complex=True)
        x = x.abs() ** 2
        x = (torch.matmul(self.banks, x) + 1e-5).log()
        return (x + 4.5) / 5.0


def load_mn10(device):
    import torch
    sys.path.insert(0, EFFAT_ROOT)
    # helpers.utils は import 時に相対パスで CSV を読むので、使う NAME_TO_WIDTH だけの代わりを入れる
    helpers = types.ModuleType("helpers")
    utils = types.ModuleType("helpers.utils")
    utils.NAME_TO_WIDTH = lambda name: 1.0
    helpers.utils = utils
    sys.modules.setdefault("helpers", helpers)
    sys.modules.setdefault("helpers.utils", utils)
    from models.mn.model import get_model
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):   # get_model はモデル全体を print する
        m = get_model(width_mult=1.0, pretrained_name=None)
    m.load_state_dict(torch.load(MN10_CKPT, map_location="cpu"))
    return m.to(device).eval()


def _load_wav(path: str) -> np.ndarray:
    import scipy.io.wavfile as wavfile
    from scipy.signal import resample_poly
    sr, x = wavfile.read(path)
    x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 1.0)
    if x.ndim == 2:
        x = x.mean(1)
    x = x[: int(sr * MAX_SEC)]
    if sr != SR:
        g = math.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def stage_tok(args):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    clips = json.load(open(os.path.join(args.out, "clips.json")))
    N = len(clips)
    tok = np.memmap(os.path.join(args.out, "tok.dat"), dtype="float16", mode="w+", shape=(N, MAX_TOK, D_TOK))
    tlen = np.zeros(N, dtype=np.int16)
    dev = "cuda"
    mel, model = MelEval(dev), load_mn10(dev)

    def path(c):
        sub = "FSD50K.eval_audio" if c["split"] == "eval" else "FSD50K.dev_audio"
        return os.path.join(FSD_ROOT, sub, c["fname"] + ".wav")

    t0 = time.time()
    c_path = [path(c) for c in clips]
    with ThreadPoolExecutor(args.workers) as ex, torch.no_grad():
        for k, x in enumerate(ex.map(_load_wav, c_path)):
            w = torch.from_numpy(x)[None].to(dev)
            if w.shape[1] < SR // 2:   # 0.5 秒未満は 0.5 秒までゼロで埋める (最低 2 トークン)
                w = torch.nn.functional.pad(w, (0, SR // 2 - w.shape[1]))
            spec = mel(w)[None]   # パワースペクトルは fp16 の範囲を超えうるので fp32 で計算する
            with torch.autocast("cuda", dtype=torch.float16):
                _, fmaps = model._forward_impl(spec, return_fmaps=True)
            f = fmaps[-1].float().mean(2)[0].transpose(0, 1)   # (T', 960)
            assert torch.isfinite(f).all(), f"非有限値: {c_path[k]}"
            n = min(MAX_TOK, f.shape[0])
            tok[k, :n] = f[:n].cpu().numpy().astype(np.float16)
            tlen[k] = n
            if (k + 1) % 2000 == 0:
                print(f"  tok {k + 1:,}/{N:,}  {time.time() - t0:.0f}s", flush=True)
    tok.flush()
    np.save(os.path.join(args.out, "tok_len.npy"), tlen)
    print(f"tok: {N:,} クリップ  平均 {tlen.mean():.1f} トークン  {time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["index", "tok", "all"], default="all")
    p.add_argument("--out", required=True)
    p.add_argument("--class-map", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                       "audio_class_map.json"))
    p.add_argument("--workers", type=int, default=16, help="wav の読み込みスレッド数")
    args = p.parse_args()
    if args.stage in ("index", "all"):
        stage_index(args)
    if args.stage in ("tok", "all"):
        stage_tok(args)
    json.dump({"sr": SR, "max_sec": MAX_SEC, "max_tok": MAX_TOK, "d_tok": D_TOK, "encoder": "mn10_as",
               "min_clips": MIN_CLIPS, "min_targets": MIN_TARGETS, "sources": SOURCES},
              open(os.path.join(args.out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
