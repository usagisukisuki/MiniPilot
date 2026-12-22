"""
precompute_mel.py - OmniPromptPilot の音声入力: AP キャッシュのクリップ (clips.json) の log-mel を事前に計算する

OmniDeBERTa (arXiv 2612.11176) §3.2 と同じ前処理: 16 kHz、128 bin の log-mel、窓 20 ms (320)、hop 10 ms (160)、
n_fft 512。先頭 10 秒まで (最大 1000 フレーム)。mel フィルタは precompute_audio.py と同じ kaldi 式の三角フィルタ
(0 Hz〜8 kHz)。値は log(mel + 1e-5)。全クリップの平均 / 標準偏差 (bin ごとではなくスカラー) を meta に入れ、
モデル側で正規化する。

出力 (--ap-cache の下):
  mel.dat       (N, 1000, 128) float16 (clips.json の行順、長さより後ろは 0)
  mel_len.npy   (N,) int16  フレーム数
  mel_meta.json {"sr", "n_mels", "win", "hop", "n_fft", "max_frames", "mean", "std"}

使い方:
  bash tools/run_gpu0.sh tools/precompute_mel.py --ap-cache /data2/kato/dataset/ap_cache_fsd50k
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import precompute_audio as PA  # noqa: E402

SR, N_MELS, WIN, HOP, N_FFT, MAX_SEC = 16000, 128, 320, 160, 512, 10
MAX_FRAMES = MAX_SEC * SR // HOP   # 1000


def load_wav16k(path: str) -> np.ndarray:
    """precompute_audio._load_wav (32 kHz、先頭 10 秒) → 16 kHz。"""
    from scipy.signal import resample_poly
    return resample_poly(PA._load_wav(path), 1, 2).astype(np.float32)


class LogMel:
    def __init__(self, device):
        self.device = device
        self.window = torch.hann_window(WIN, device=device)
        banks = PA._kaldi_mel_banks(N_MELS, N_FFT, SR, 0.0, SR / 2)          # (n_mels, n_fft//2 + 1)
        self.banks = torch.from_numpy(banks).float().to(device)

    @torch.no_grad()
    def __call__(self, x: np.ndarray) -> np.ndarray:
        """波形 (T,) → log-mel (frames, n_mels)。"""
        w = torch.from_numpy(x).to(self.device)
        if len(w) < WIN:
            w = torch.nn.functional.pad(w, (0, WIN - len(w)))
        spec = torch.stft(w, N_FFT, hop_length=HOP, win_length=WIN, window=self.window, center=True,
                          return_complex=True).abs() ** 2                      # (n_fft//2 + 1, frames)
        mel = (self.banks @ spec).clamp_min(0)
        return torch.log(mel + 1e-5).T[:MAX_FRAMES].cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ap-cache", default="/data2/kato/dataset/ap_cache_fsd50k")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    clips = json.load(open(os.path.join(args.ap_cache, "clips.json")))
    N = len(clips)
    mel_dat = np.memmap(os.path.join(args.ap_cache, "mel.dat"), dtype="float16", mode="w+",
                        shape=(N, MAX_FRAMES, N_MELS))
    mel_len = np.zeros(N, dtype=np.int16)

    def path(c):
        sub = "FSD50K.eval_audio" if c["split"] == "eval" else "FSD50K.dev_audio"
        return os.path.join(PA.FSD_ROOT, sub, c["fname"] + ".wav")

    lm = LogMel("cuda")
    s1, s2, cnt = 0.0, 0.0, 0
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for k, x in enumerate(ex.map(load_wav16k, [path(c) for c in clips])):
            m = lm(x)
            assert np.isfinite(m).all(), f"非有限値: {path(clips[k])}"
            mel_dat[k, :len(m)] = m
            mel_len[k] = len(m)
            s1 += float(m.sum())
            s2 += float((m.astype(np.float64) ** 2).sum())
            cnt += m.size
            if (k + 1) % 2000 == 0:
                print(f"  {k + 1}/{N}  {time.time() - t0:.0f}s", flush=True)
    mel_dat.flush()
    np.save(os.path.join(args.ap_cache, "mel_len.npy"), mel_len)
    mean = s1 / cnt
    std = float(np.sqrt(s2 / cnt - mean ** 2))
    json.dump({"sr": SR, "n_mels": N_MELS, "win": WIN, "hop": HOP, "n_fft": N_FFT, "max_frames": MAX_FRAMES,
               "mean": mean, "std": std}, open(os.path.join(args.ap_cache, "mel_meta.json"), "w"), indent=1)
    print(f"done: {N} clips  frames mean={mel_len.mean():.0f}  log-mel mean={mean:.3f} std={std:.3f}  "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
