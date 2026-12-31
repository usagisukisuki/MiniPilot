# 画像プロンプト: 見本を枠で囲んで、同じものを探す

見本の画像の一部を枠で囲むと、別の画像から同じもの (物・部分・色・素材・模様・状態・まったく同じ物) を探す。
[MiniPilot-Omni](omni_prompt_pilot.md) を土台にしていて、**見本を通すのは MiniLM だけ**。テキストと音声のプロンプトはそのまま使える。

いろいろな方法を試し、一番良かった 1 つだけを残した (2026-12-31)。

- 残した重み: `result/ckpts_ip_omni_distill_full/best_model.pth`
- モデル: `image_prompt.py` の `OmniMatchPilot`

## 仕組み

```
見本 (枠の 2 倍の範囲を 224px で切り出す)
  └ 畳み込みの入口 ★ → 14×14 トークン → MiniLM (画像用の FFN ★)
       ├ 枠の中のトークン → connector → GCA の key / value          … 意味で探す
       └ img_distill ★ (DINOv3 の最終層をまねた特徴) ──┐
                                                        ↓
探す画像 → DINOv3 + GCA → 最終の特徴 ─────→ 見比べる (match_maps) → 小さい MLP ★ → 特徴に足す → ヘッド → ヒートマップ
```

★ = 学習するもの (833 万)。DINOv3、MiniLM の本体、connector、GCA、ヘッドはテキスト用のまま凍結。

**見比べる** (`match_maps`、学習する重みなし) は、探す画像のマスごとに次の 3 つを計算する。
1. 枠の中と、どれだけ似ているか
2. 枠の外と、どれだけ似ているか
3. 周りとの違い方が、枠の中と同じか

## 学習

元の MiniPilot の学習データ (LVIS / Mapillary / VG) だけを使う。異常検知のデータは学習に使っていない。

1. **蒸留だけの事前学習** (8,000 回、約 1 時間): 画像の無作為な場所を切り出し、MiniLM の出力を DINOv3 の最終層に近づける。ラベルは使わない。
2. **物探しの学習** (24,000 回、約 3 時間 20 分): 出題は「同じ種類の物」65%、「同じ説明の領域」25%、「まったく同じ物」10%。
   損失 = ヒートマップの CE + 0.5 × presence の BCE + 名前の文埋め込みに近づける + 1 と同じ蒸留

DINOv3 に見本を通すのは、学習中に蒸留のお手本を作るときだけ。

## 結果

物探し = 10 項目の正解率の平均。欠陥の点数は AUROC (入力 448、見本 1 枚。50 = 当てずっぽう)。
「他の欠陥」= 見本と同じ種類の欠陥を、違う種類の欠陥と見分ける。「正常」= 正常な画像と見分ける。

| | 物探し | MVTec 他の欠陥 | MVTec 正常 | VisA 他の欠陥 | VisA 正常 |
|---|---|---|---|---|---|
| 元の Omni | 43.9% | 57.2 | 76.5 | 54.7 | 58.2 |
| **残した方法** | **62.2%** | **67.4** | 76.5 | **64.1** | **69.5** |

(元の Omni の MVTec は、入力 224 で測ったときの値)

- VisA の差の 95% 区間: 他の欠陥 +9.4 [+5.6, +13.0]、正常 +11.3 [+6.7, +16.1]
- MVTec は開発中に何度も見たので、VisA の方が公平な評価。VisA は最後に 1 回だけ測った。

### 同じ種類の物を探す ([results.md](results.md#visual-prompt) と同じ問題)

正解率 (PA)。`tools/eval_ip_category.py` で測った。

| | COCO | LVIS | Mapillary |
|---|---|---|---|
| 元の Omni | 78.0% | 66.9% | 63.8% |
| **残した方法** | 77.4% | **72.3%** | **64.7%** |
| 差の 95% 区間 | −0.6 [−1.3, +0.0] | +5.3 [+4.5, +6.1] | +1.0 [+0.2, +1.8] |

残した方法は、COCO の「種類と枠」を学習に使っていない (元の Omni は使っている)。

### 弱いところ
- 欠陥の点数は 65 点前後で、実用にはまだ遠い。
- 小さい欠陥に弱い。VisA の欠陥は多くの品目で画像の 0.2% 前後しかなく、1 〜 2 マス分しかない。
- VisA の capsules では、「正常」が 26 点で、正常な画像の方に強く反応する。

## 試したほかの方法

| 方法 | 物探し | MVTec 他の欠陥 | 採らなかった理由 |
|---|---|---|---|
| 専用の GCA + 見比べる (vg_match) | 62.6% | 73.6 | 見本を DINOv3 に通す |
| 専用の GCA、1 本の流れ (one) | 64.8% | 74.1 | 同上 |
| Omni + 見比べる、6,000 回 (omni) | 56.7% | 72.5 | 同上 |
| Omni + 見比べる、24,000 回 (omni_full) | 60.1% | 72.0 | 同上 |
| 見本の画像全体を入れる (omni_whole) | 54.6% | 61.1 | 切り出しより悪い |
| MiniLM だけ、6,000 回 (omni_minilm) | 52.4% | 62.2 | 学習が足りない |
| MiniLM だけ、24,000 回 (omni_minilm_full) | 58.5% | 66.1 | 事前学習を足した方が物探しが良い |
| **蒸留の事前学習 + 24,000 回 (omni_distill_full)** | **62.2%** | **67.4** | **採用** |
| さらに人工の傷 + 蒸留を強める (omni_keep_full) | 60.8% | 68.5 | 欠陥の +1.1 は誤差の範囲で、物探しは下がった |

- 点数だけなら、見本を DINOv3 にも通す方法の方が高い。「見本は MiniLM だけ」の条件の中で一番良いものを選んだ。
- その差 (MVTec の他の欠陥で 4.6 点) の多くは、MiniLM が DINOv3 をまねきれていない分。残した方法で、見本だけ本物の DINOv3 の特徴に替えると 70.1 点になる。
- 人工の傷を混ぜてまねを強めると、まねの損失は欠陥の画像で 0.74 → 0.61 に下がったが、点数はほとんど上がらなかった。

全部のコード・重み・ログ・図は `result/archive_image_prompt/` に保管してある (git の管理外)。

## 使い方

```python
import torch
from PIL import Image
import dataset as D
from image_prompt import load_image_prompt

m, tf = load_image_prompt("./result/ckpts_ip_omni_distill_full/best_model.pth"), D._full_img_transform

def reference(path, x1, y1, x2, y2):                # 枠は画像の幅と高さで割った値 (0 〜 1)
    im, w, h = Image.open(path).convert("RGB"), x2 - x1, y2 - y1
    l, t, r, b = max(0, x1 - w / 2), max(0, y1 - h / 2), min(1, x2 + w / 2), min(1, y2 + h / 2)
    W, H = im.size
    x = im.resize((224, 224), Image.BICUBIC, box=(l * W, t * H, r * W, b * H))
    q = [(x1 - l) / (r - l), (y1 - t) / (b - t), (x2 - l) / (r - l), (y2 - t) / (b - t)]
    return tf(224)(x)[None].cuda(), torch.tensor([q]).cuda()

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    prompt = m.encode(*reference("ref.jpg", 0.3, 0.3, 0.6, 0.6))      # 何度でも使い回せる
    z = m.heat(tf(448)(Image.open("target.jpg").convert("RGB"))[None].cuda(), prompt)   # (1, 28×28) のロジット
```

学習から評価まで: `systemd-run --user --scope bash tools/run_image_prompt.sh <名前>` (GPU 0 だけを使う)

| ファイル | 役割 |
|---|---|
| `image_prompt.py` | モデル |
| `tools/build_vg_groups.py` | VG の説明文から「同じ説明の領域」を作る |
| `tools/copy_img_cache.py` | 縮小画像を SSD に写す (HDD だと学習が遅い) |
| `tools/pretrain_ip_distill.py` | 1. 蒸留だけの事前学習 |
| `tools/train_image_prompt.py` | 2. 物探しの学習と、10 項目の評価 |
| `tools/eval_anomaly_ip.py`、`tools/eval_visa_ip.py` | MVTec と VisA の評価 |
| `tools/eval_ip_category.py` | 同じ種類の物を探す問題 (COCO / LVIS / Mapillary) の評価 |
| `tools/vis_image_prompt.py` | ヒートマップの図 (`result/image_prompt/`) |
