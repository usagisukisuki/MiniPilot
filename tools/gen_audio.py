"""
gen_audio.py - 音声プロンプトの学習データを、テキストから音を作るモデル (AudioLDM2) で増やす

FSD50K のクリップはカテゴリによっては train が 50〜100 本しかなく、OmniPromptPilot の音声側が過学習する。
カテゴリごとの説明文 (PROMPTS) から音を生成し、凍結した mn10 (AudioSet) で狙ったカテゴリと判定されたものだけを
train に足す。val / eval は実際の FSD50K のクリップのまま。

--stage gen    : AudioLDM2 (cvssp/audioldm2、16 kHz) で カテゴリごとに --per-cat 本生成し、<wav-dir>/<cat>/<i>.wav に
                 保存する (長さは 4〜10 秒からランダム)。途中から再開できる (あるファイルは飛ばす)。
--stage filter : mn10 の AudioSet ロジットで、カテゴリに対応する FSD50K ラベル (tools/audio_class_map.json) の
                 最大の確率を出す。それが実際の train クリップの確率の下位 --real-pct % 以上なら残す。
                 <wav-dir>/scores.json に保存。
--stage cache  : 実際のクリップの AP キャッシュ (--ap-cache) に残った生成クリップを train として足した新しい
                 キャッシュ (--out) を作る。mel.dat / tok.dat は実際のクリップの分をコピーし、生成クリップの分を
                 precompute_mel.py / precompute_audio.py と同じ前処理で足す。log-mel の平均 / 標準偏差は実際の
                 クリップのものをそのまま使う (比較のため正規化を変えない)。

使い方:
  bash tools/run_gpu0.sh tools/gen_audio.py --stage gen
  bash tools/run_gpu0.sh tools/gen_audio.py --stage filter
  bash tools/run_gpu0.sh tools/gen_audio.py --stage cache
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import precompute_audio as PA  # noqa: E402
import precompute_mel as PM  # noqa: E402

GEN_SR = 16000

# カテゴリごとの説明文 (FSD50K のラベル / tools/audio_class_map.json に合わせる)
PROMPTS = {
    "coco:person": ["a man speaking", "a woman talking", "a child speaking and laughing", "people having a conversation",
                    "a crowd cheering and applauding", "a person coughing", "footsteps walking on a floor",
                    "a woman singing", "a person whispering", "people clapping hands"],
    "coco:dog": ["a dog barking", "a dog barking loudly outdoors", "a small dog yapping", "a dog growling and barking",
                 "a large dog barking in a yard"],
    "coco:cat": ["a cat meowing", "a cat purring", "a kitten meowing", "a cat hissing and meowing"],
    "coco:bird": ["birds chirping", "a bird singing in the forest", "seagulls calling at the beach",
                  "a rooster crowing", "crows cawing", "birds tweeting in the morning"],
    "coco:car": ["a car passing by on the road", "a car engine revving", "a car horn honking",
                 "a race car speeding by", "a car driving on a street"],
    "coco:motorcycle": ["a motorcycle engine revving", "a motorcycle passing by", "a motorbike accelerating",
                        "a motorcycle idling"],
    "coco:bus": ["a bus driving by", "a city bus engine idling", "a bus stopping with air brakes",
                 "inside a moving bus"],
    "coco:truck": ["a truck driving by", "a heavy truck engine", "a truck reversing with beeping",
                   "a diesel truck accelerating"],
    "coco:train": ["a train passing by", "a train horn blowing", "a train on the tracks clattering",
                   "a subway train arriving at a station"],
    "coco:boat": ["a motor boat on the water", "a boat engine running", "a speedboat passing by",
                  "a ship horn and water waves"],
    "coco:airplane": ["an airplane flying overhead", "a jet airplane taking off", "a propeller plane flying",
                      "an airplane engine roaring"],
    "coco:bicycle": ["a bicycle bell ringing", "a bicycle riding on a road", "a bike chain clicking",
                     "a bicycle passing by"],
    "coco:skateboard": ["a skateboard rolling on concrete", "a skateboarder doing tricks", "skateboard wheels on pavement",
                        "a skateboard landing a jump"],
    "coco:scissors": ["scissors cutting paper", "scissors snipping", "cutting hair with scissors",
                      "scissors opening and closing"],
    "coco:clock": ["a clock ticking", "a clock tick tock", "a wall clock ticking in a quiet room",
                   "a grandfather clock chiming"],
    "coco:toilet": ["a toilet flushing", "a toilet flush and water refilling", "flushing a toilet in a bathroom"],
    "coco:sink": ["water filling a sink", "washing hands in a sink", "water running into a kitchen sink",
                  "washing dishes in a sink"],
    "coco:microwave": ["a microwave oven running and beeping", "a microwave humming", "a microwave door opening and beep",
                       "a microwave oven heating food"],
    "coco:keyboard": ["typing on a computer keyboard", "fast typing on a keyboard", "keyboard keys clicking",
                      "a mechanical keyboard typing"],
    "lvis:printer": ["a printer printing paper", "an inkjet printer running", "a printer feeding paper",
                     "an office printer printing"],
    "lvis:camera": ["a camera shutter clicking", "a camera taking photos", "a camera shutter and flash",
                    "a camera taking a burst of photos"],
    "lvis:telephone": ["a telephone ringing", "a phone ringtone", "an old telephone bell ringing",
                       "a mobile phone ringing"],
    "lvis:faucet": ["water running from a faucet", "a tap turned on and off", "water dripping from a faucet",
                    "a faucet running water"],
    "lvis:fan": ["an electric fan whirring", "a mechanical fan humming", "a ceiling fan spinning",
                 "a desk fan running"],
    "lvis:cabinet": ["a cupboard door opening and closing", "a cabinet door creaking", "closing a kitchen cabinet",
                     "a wooden cupboard door slamming"],
    "lvis:drawer": ["a drawer opening and closing", "a desk drawer sliding", "pulling out a kitchen drawer",
                    "a wooden drawer closing"],
    "lvis:key": ["keys jangling", "a bunch of keys jingling", "keys rattling in a hand",
                 "keys jingling on a keyring"],
    "lvis:guitar": ["an acoustic guitar playing", "an electric guitar solo", "guitar strumming chords",
                    "a bass guitar playing", "fingerpicking an acoustic guitar"],
}
NEG_PROMPT = "low quality, noise, distortion"


def load_cats(ap_cache: str) -> list[dict]:
    return json.load(open(os.path.join(ap_cache, "categories.json")))


def wav_path(wav_dir: str, k: int, i: int) -> str:
    return os.path.join(wav_dir, f"{k:02d}", f"{i:04d}.wav")


def stage_gen(args):
    import scipy.io.wavfile as wavfile
    from diffusers import AudioLDM2Pipeline
    cats = load_cats(args.ap_cache)
    assert all(c["key"] in PROMPTS for c in cats), [c["key"] for c in cats if c["key"] not in PROMPTS]
    from transformers import GenerationMixin
    pipe = AudioLDM2Pipeline.from_pretrained(args.model, torch_dtype=torch.float16).to("cuda")
    # diffusers の AudioLDM2 は GPT2Model の _get_initial_cache_position などを呼ぶが、transformers 4.50 以降は
    # GenerationMixin を持つクラスにしかない。読み込んだ GPT2Model に GenerationMixin を混ぜて補う。
    lm = pipe.language_model
    if not hasattr(lm, "_get_initial_cache_position"):
        lm.__class__ = type(type(lm).__name__ + "Gen", (type(lm), GenerationMixin), {})
    pipe.set_progress_bar_config(disable=True)
    # 先に全部のジョブ (カテゴリ, 番号, 説明文, 長さ, seed) を決める。jobs.json があればその分はそのまま使い
    # (--per-cat を増やして追加生成しても、生成済みのファイルとジョブが食い違わない)、足りない分だけ足す
    jp = os.path.join(args.wav_dir, "jobs.json")
    old = {(j["cat"], j["i"]): (j["cat"], j["i"], j["prompt"], j["sec"], j["seed"])
           for j in (json.load(open(jp)) if os.path.exists(jp) else [])}
    rng = np.random.default_rng(args.seed)
    jobs = []
    for k, c in enumerate(cats):
        ps = PROMPTS[c["key"]]
        for i in range(args.per_cat):
            sec, seed = float(rng.choice([4.0, 6.0, 8.0, 10.0])), int(rng.integers(2 ** 31))
            jobs.append(old.get((k, i), (k, i, ps[i % len(ps)], sec, seed)))
    os.makedirs(args.wav_dir, exist_ok=True)
    json.dump([{"cat": j[0], "i": j[1], "prompt": j[2], "sec": j[3], "seed": j[4]} for j in jobs],
              open(os.path.join(args.wav_dir, "jobs.json"), "w"), indent=0)
    todo = [j for j in jobs if not os.path.exists(wav_path(args.wav_dir, j[0], j[1]))]
    print(f"{len(jobs)} ジョブ (未生成 {len(todo)})", flush=True)
    # 同じ長さのものをまとめてバッチにする
    todo.sort(key=lambda j: (j[3], j[0], j[1]))
    t0, done = time.time(), 0
    for b in range(0, len(todo), args.batch):
        grp = [j for j in todo[b:b + args.batch]]
        by_len = {}
        for j in grp:
            by_len.setdefault(j[3], []).append(j)
        for sec, js in by_len.items():
            gens = [torch.Generator("cuda").manual_seed(j[4]) for j in js]
            out = pipe([j[2] for j in js], negative_prompt=[NEG_PROMPT] * len(js),
                       num_inference_steps=args.steps, audio_length_in_s=sec, guidance_scale=args.guidance,
                       generator=gens).audios
            for j, a in zip(js, out):
                p = wav_path(args.wav_dir, j[0], j[1])
                os.makedirs(os.path.dirname(p), exist_ok=True)
                a = np.clip(a, -1, 1)
                wavfile.write(p + ".tmp.wav", GEN_SR, (a * 32767).astype(np.int16))
                os.replace(p + ".tmp.wav", p)
        done += len(grp)
        el = time.time() - t0
        print(f"  {done}/{len(todo)}  {el:.0f}s  (残り {el / done * (len(todo) - done) / 60:.0f} 分)", flush=True)


def cat_class_index(cats: list[dict], class_map: str) -> list[list[int]]:
    """カテゴリ → AudioSet (mn10 の出力) のクラス番号。FSD50K のラベル名 → mid → AudioSet の番号。"""
    cmap = json.load(open(class_map))["map"]
    voc = {r[1]: r[2] for r in csv.reader(open(os.path.join(PA.FSD_ROOT, "FSD50K.ground_truth", "vocabulary.csv")))}
    as_idx = {r["mid"]: int(r["index"]) for r in
              csv.DictReader(open(os.path.join(PA.EFFAT_ROOT, "metadata", "class_labels_indices.csv")))}
    out = []
    for c in cats:
        ids = [as_idx[voc[lab]] for lab in cmap[c["key"]] if voc[lab] in as_idx]
        assert ids, c["key"]
        out.append(ids)
    return out


def load_gen_wav32k(path: str) -> np.ndarray:
    return PA._load_wav(path)   # 16 kHz → 32 kHz、先頭 10 秒


def mn10_scores(paths: list[str], cls: list[list[int]], dev: str = "cuda") -> np.ndarray:
    """各クリップ → カテゴリごとの mn10 の確率 (対応する AudioSet クラスの最大)。(N, n_cats)"""
    from concurrent.futures import ThreadPoolExecutor
    mel, model = PA.MelEval(dev), PA.load_mn10(dev)
    scores = []
    with ThreadPoolExecutor(8) as ex, torch.no_grad():
        for x in ex.map(load_gen_wav32k, paths):
            w = torch.from_numpy(x)[None].to(dev)
            if w.shape[1] < PA.SR // 2:
                w = torch.nn.functional.pad(w, (0, PA.SR // 2 - w.shape[1]))
            logit, _ = model._forward_impl(mel(w)[None])
            p = torch.sigmoid(logit.float())[0]
            scores.append([float(p[ids].max()) for ids in cls])
    return np.array(scores)


def stage_filter(args):
    """生成クリップの、そのカテゴリの確率が、実際の train クリップの確率の下位 --real-pct % 以上なら残す
    (mn10 が元々低い確率しか出さないカテゴリもあるので、しきい値はカテゴリごとに実際のクリップで決める)。"""
    cats = load_cats(args.ap_cache)
    jobs = json.load(open(os.path.join(args.wav_dir, "jobs.json")))
    cls = cat_class_index(cats, args.class_map)
    real_path = os.path.join(args.ap_cache, "mn10_scores_train.npy")
    real = [c for c in json.load(open(os.path.join(args.ap_cache, "clips.json"))) if c["split"] == "train"]
    if os.path.exists(real_path):
        rs = np.load(real_path)
    else:
        rs = mn10_scores([os.path.join(PA.FSD_ROOT, "FSD50K.dev_audio", c["fname"] + ".wav") for c in real], cls)
        np.save(real_path, rs)
    rcat = np.array([c["cat"] for c in real])
    r_own = rs[np.arange(len(rs)), rcat]
    thr = np.array([np.percentile(r_own[rcat == k], args.real_pct) for k in range(len(cats))])

    s = mn10_scores([wav_path(args.wav_dir, j["cat"], j["i"]) for j in jobs], cls)
    cat = np.array([j["cat"] for j in jobs])
    own = s[np.arange(len(s)), cat]
    keep = own >= thr[cat]
    print(f"  {'category':30s} {'kept':>5s} / {'gen':>4s}  {'thr':>6s}  {'median p (gen)':>14s} {'(real)':>7s}")
    for k, c in enumerate(cats):
        m = cat == k
        print(f"  {c['key']:30s} {keep[m].sum():5d} / {m.sum():4d}  {thr[k]:6.3f}  {np.median(own[m]):14.3f} "
              f"{np.median(r_own[rcat == k]):7.3f}")
    print(f"合計 {keep.sum()} / {len(keep)} を残す (real_pct={args.real_pct})", flush=True)
    json.dump({"real_pct": args.real_pct, "thr": thr.tolist(), "scores": s.tolist(), "keep": keep.tolist()},
              open(os.path.join(args.wav_dir, "scores.json"), "w"))


def stage_cache(args):
    src, out = args.ap_cache, args.out
    assert os.path.abspath(src) != os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    jobs = json.load(open(os.path.join(args.wav_dir, "jobs.json")))
    keep = json.load(open(os.path.join(args.wav_dir, "scores.json")))["keep"]
    gen = [j for j, kp in zip(jobs, keep) if kp]
    for f in ("categories.json", "targets_train.npz", "targets_val.npz", "meta.json"):
        shutil.copy(os.path.join(src, f), os.path.join(out, f))
    meta = json.load(open(os.path.join(src, "meta.json")))
    mel_meta = json.load(open(os.path.join(src, "mel_meta.json")))
    real = json.load(open(os.path.join(src, "clips.json")))
    N0, N = len(real), len(real) + len(gen)
    clips = real + [{"fname": os.path.relpath(wav_path(args.wav_dir, j["cat"], j["i"]), args.wav_dir),
                     "split": "train", "cat": j["cat"], "gen": True} for j in gen]
    T, M = mel_meta["max_frames"], mel_meta["n_mels"]
    K, Dt = meta["max_tok"], meta["d_tok"]
    print(f"実際のクリップ {N0} + 生成 {len(gen)} = {N}", flush=True)

    # 生成クリップの分をメモリ上で計算する: log-mel (16 kHz) と mn10 のトークン (32 kHz)
    # (大きな memmap にクリップごとに書くと遅いので、最後に実際のクリップの分のファイルの後ろへまとめて書く)
    from concurrent.futures import ThreadPoolExecutor
    from scipy.signal import resample_poly
    t0 = time.time()
    G = len(gen)
    g_mel = np.zeros((G, T, M), dtype=np.float16)
    g_tok = np.zeros((G, K, Dt), dtype=np.float16)
    g_mlen, g_tlen = np.zeros(G, np.int16), np.zeros(G, np.int16)
    dev = "cuda"
    lm, mel32, mn10 = PM.LogMel(dev), PA.MelEval(dev), PA.load_mn10(dev)
    paths = [wav_path(args.wav_dir, j["cat"], j["i"]) for j in gen]
    with ThreadPoolExecutor(8) as ex, torch.no_grad():
        for n, x32 in enumerate(ex.map(load_gen_wav32k, paths)):
            m = lm(resample_poly(x32, 1, 2).astype(np.float32))
            assert np.isfinite(m).all(), paths[n]
            g_mel[n, :len(m)] = m
            g_mlen[n] = len(m)
            w = torch.from_numpy(x32)[None].to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                _, fmaps = mn10._forward_impl(mel32(w)[None], return_fmaps=True)
            f = fmaps[-1].float().mean(2)[0].transpose(0, 1)
            k = min(K, f.shape[0])
            g_tok[n, :k] = f[:k].cpu().numpy().astype(np.float16)
            g_tlen[n] = k
            if (n + 1) % 2000 == 0:
                print(f"  {n + 1}/{G}  {time.time() - t0:.0f}s", flush=True)
    print(f"  生成クリップの特徴 {time.time() - t0:.0f}s", flush=True)

    # 実際のクリップの分のファイルをコピーし、後ろに生成クリップの分を足す
    for name, arr in (("mel.dat", g_mel), ("tok.dat", g_tok)):
        shutil.copyfile(os.path.join(src, name), os.path.join(out, name))
        with open(os.path.join(out, name), "ab") as f:
            f.write(arr.tobytes())
    assert os.path.getsize(os.path.join(out, "mel.dat")) == N * T * M * 2
    assert os.path.getsize(os.path.join(out, "tok.dat")) == N * K * Dt * 2
    mel_len = np.concatenate([np.load(os.path.join(src, "mel_len.npy")), g_mlen])
    tok_len = np.concatenate([np.load(os.path.join(src, "tok_len.npy")), g_tlen])
    np.save(os.path.join(out, "mel_len.npy"), mel_len)
    np.save(os.path.join(out, "tok_len.npy"), tok_len)
    json.dump(clips, open(os.path.join(out, "clips.json"), "w"))
    json.dump({**mel_meta, "gen_wav_dir": args.wav_dir, "n_gen": len(gen)},
              open(os.path.join(out, "mel_meta.json"), "w"), indent=1)
    print(f"done: {out}  {time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["gen", "filter", "cache"], required=True)
    p.add_argument("--ap-cache", default="/data2/kato/dataset/ap_cache_fsd50k")
    p.add_argument("--wav-dir", default="/data2/kato/dataset/fsd50k_gen_audioldm2")
    p.add_argument("--out", default="/data2/kato/dataset/ap_cache_fsd50k_gen")
    p.add_argument("--class-map", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                       "audio_class_map.json"))
    p.add_argument("--model", default="cvssp/audioldm2")
    p.add_argument("--per-cat", type=int, default=200)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--guidance", type=float, default=3.5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--real-pct", type=float, default=20.0, help="filter: 実際のクリップの確率の下位何 % をしきい値にするか")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    {"gen": stage_gen, "filter": stage_filter, "cache": stage_cache}[args.stage](args)


if __name__ == "__main__":
    main()
