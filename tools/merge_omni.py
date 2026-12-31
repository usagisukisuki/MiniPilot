"""
merge_omni.py - MiniPilot-Omni の重みを 1 つにまとめる: 画像 (image_prompt.OmniMatchPilot) + 音声 (tools/train_omni.py)

画像と音声は別々に学習していて、重みも別の部品に入っている (MiniLM の FFN の複製、入口、区切りトークン、モダリティ埋め込み)。
画像のチェックポイントに音声の部品を入れて保存し、テキスト・画像・音声の出力が元のモデルと完全に一致することを確かめる。
--eval なら、まとめたモデルの音声プロンプトを FSD50K の eval クリップで測る。

使い方: bash tools/run_gpu0.sh tools/merge_omni.py [--eval]
"""
import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from image_prompt import load_image_prompt  # noqa: E402
from model import OmniPromptPilot, _PromptView  # noqa: E402
from test import load_tiny  # noqa: E402
from train_ap import APCache, APMetrics, evaluate, fmt  # noqa: E402
from train_omni import MelDataset  # noqa: E402

DEV = "cuda"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", default="./result/ckpts_ip_omni_distill_full/best_model.pth")
    p.add_argument("--audio", default="./result/ckpts_omni_ao_gen/best_audio.pth")
    p.add_argument("--out", default="./result/ckpts_minipilot_omni/best_model.pth")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--ap-cache", default="/data2/kato/dataset/ap_cache_fsd50k")
    a = p.parse_args()
    ic, ac = (torch.load(q, map_location="cpu", weights_only=True) for q in (a.image, a.audio))
    st, au, ag = dict(ic["state"]), ac["omni_state"], ac["args"]
    assert not ag.get("aud_gca") and not ag.get("lora_rank"), "音声用の GCA / LoRA を持つ重みには未対応"
    mel = json.load(open(os.path.join(ag["ap_cache"], "mel_meta.json")))   # 学習に使ったキャッシュの平均と標準偏差
    names = [k for k in st if (k.startswith("aud_") and "distill" not in k) or ".experts.audio." in k]
    for k in names:
        assert st[k].shape == au[k].shape, k
        st[k] = au[k]
    for k, i in (("markers", slice(2, 4)), ("modality", slice(1, 2))):     # 行ごとに画像 / 音声が分かれている
        st[k] = st[k].clone()
        st[k][i] = au[k][i]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save({"state": st, "args": ic["args"], "step": ic["step"], "mel": {"mean": mel["mean"], "std": mel["std"]},
                "from": {"image": a.image, "audio": a.audio}}, a.out)
    print(f"音声の部品 {len(names)} 個を入れて保存: {a.out}")

    m, img_m, base = load_image_prompt(a.out), load_image_prompt(a.image), load_tiny(ic["args"]["base_ckpt"]).to(DEV).eval()
    aud_m = OmniPromptPilot(load_tiny(ag["base_ckpt"]), ref_size=ag["ref_size"], n_mels=mel["n_mels"], audio_ch=ag["audio_ch"],
                            mel_mean=mel["mean"], mel_std=mel["std"], img_stem=ag.get("img_stem", "patch")).to(DEV)
    aud_m.load_state_dict(au, strict=False)
    aud_m.eval()
    g = torch.Generator().manual_seed(0)
    x, r = (torch.randn(8, 3, 224, 224, generator=g).to(DEV) for _ in range(2))
    b = torch.tensor([[.25, .25, .75, .75]]).repeat(8, 1).to(DEV)
    s, n = (torch.randn(8, 400, mel["n_mels"], generator=g) * mel["std"] + mel["mean"]).to(DEV), torch.arange(50, 401, 50).to(DEV)
    t = ["a red car on the left", "dog"] * 4
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for name, u, v in (("テキスト", m.base(x, t), base(x, t)), ("画像", m(x, r, b), img_m(x, r, b)),
                           ("音声", m.forward_audio(x, s, n), aud_m.forward_audio(x, s, n))):
            print(f"{name}: 元のモデルと一致 {torch.equal(u, v)}  最大の差 {float((u - v).abs().max()):.2g}")
            assert torch.equal(u, v), name
    P = lambda ok: sum(q.numel() for k, q in m.named_parameters() if ok(k)) / 1e6  # noqa: E731
    new = lambda k: not k.startswith("base.") or ".experts." in k  # noqa: E731
    from torch.utils.flop_counter import FlopCounterMode
    fl = []
    for f in (lambda: m.base(x[:1], t[:1]), lambda: m(x[:1], r[:1], b[:1]), lambda: m.forward_audio(x[:1], torch.zeros(1, 1000, mel["n_mels"]).to(DEV), torch.tensor([1000]).to(DEV))):
        with torch.no_grad(), FlopCounterMode(display=False) as c:
            f()
        fl.append(c.get_total_flops() / 1e9)
    print(f"パラメータ {P(lambda k: True):.2f}M (MiniPilot の上で学習した分 {P(new):.2f}M)  FLOPs テキスト {fl[0]:.2f}G 画像 {fl[1]:.2f}G 音声 (10 秒) {fl[2]:.2f}G")
    if a.eval:
        D.set_image_cache("/data2/kato/dataset/img_cache_224")
        ds = MelDataset(APCache(a.ap_cache), "val", "eval", seed=0, with_neg=True)
        res = evaluate(_PromptView(m, "audio"), DataLoader(ds, 128, num_workers=8, pin_memory=True), APMetrics(ds), 0.5)
        json.dump(res, open(os.path.join(os.path.dirname(a.out), "eval_audio.json"), "w"), indent=1)
        print(f"[音声、eval クリップ {len(ds)} 件] {fmt(res)}")


if __name__ == "__main__":
    main()
