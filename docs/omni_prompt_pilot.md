# OmniPromptPilot: MiniLM-L6 に画像パッチと音声を入れる

MiniPilot のテキストエンコーダ (MiniLM-L6, `sentence-transformers/all-MiniLM-L6-v2`) に、テキストだけでなく
**生の画像パッチ**と **log-mel の音声**も入力できるようにしたもの。プロンプトがテキスト・画像・音声のどれでも、
同じ MiniLM → connector → GCA → ヘッドの経路でヒートマップを出す。

設計は [OmniDeBERTa (arXiv 2612.11176)](https://arxiv.org/html/2612.11176v1) と
[テキスト埋め込みモデルのマルチモーダル化](テキスト埋め込みモデルのマルチモーダル化.md) の方法 D を参考にした。

- モデル: `model.py` の `OmniPromptPilot`
- 学習: `tools/train_omni.py`、log-mel の事前計算: `tools/precompute_mel.py`
- 実行スクリプト: `result/run_omni.sh` (蒸留なし)、`result/run_omni_distill.sh` (蒸留あり)
- 可視化: `tools/vis_omni.py`

## 前提: 元の MiniPilot の学習 (`train.py`)

OmniPromptPilot は、学習済みの MiniPilot (presence 版、`result/ckpts_minipilot_presence/best_model.pth`) の上に作る。
元の MiniPilot はテキストのプロンプト専用で、次のように学習している (
[Training MiniPilot](training.md#training-minipilot) も参照)。

### モデル
```
テキスト ─ MiniLM-L6 (凍結) ─ connector: MLP 384→1536→GELU→384  ★学習
                                   │ key / value
DINOv3 ViT-S/16 (凍結, 224px, 14×14 パッチ)
  ブロック 6〜11 の self-attn の前に GatedCrossAttn (8 heads)   ★学習
  x ← x + tanh(gate) · CrossAttn(LN(x), LN(text))   (gate の初期値 0 = 最初は元の DINOv3 と同じ)
  テキストの padding は key_padding_mask で落とす
     └─ lin_seg_head: Linear(384 → 1)  ★学習 → 196 パッチのロジット
```
- 学習するのは connector、GCA × 6、lin_seg_head だけで **562 万** (全体 4,992 万)。DINOv3 と MiniLM は凍結。

### 教師 (SteerViT からの蒸留)
- 教師は SteerViT (DINOv2-base + RoBERTa-large)。生徒と同じ 224px の画像を 336px にして通し、24×24 のパッチの
  ヒートマップを softmax → 14×14 に縮めて正規化する。学習データ全行の分を事前に計算してキャッシュする
  (`tools/precompute_teacher.py`、RTX 4090 で約 2.5 時間)。
- **物体マスクで鋭くする** (`--mask-cache`): 教師ヒートマップに、各パッチが物体のマスクに覆われる割合 cov を掛ける。
  teacher = normalize(steervit × (cov + 0.1))。同じクラスの別の物体などに乗った教師の質量を減らす。
  マスクは RefCOCO/+/g が COCO のポリゴン、LVIS / Mapillary が DAM の mask_rle。VG はマスクがないので SteerViT のまま。

### データ
`--dataset steervit` = SteerViT の学習データと同じ組み合わせ: RefCOCO / RefCOCO+ / RefCOCOg (参照表現)、
Visual Genome (領域の説明)、LVIS と Mapillary (Describe Anything の説明文)。学習 487 万サンプル (うち VG 431 万)。
GQA は使わない。RefCOCO/+/g の val / test と COCO val2017 の画像は presence からも除く。

### 損失

記号: 1 サンプル (画像 x、テキスト t) について、生徒のパッチのロジットを $z = (z_1, \dots, z_N)$ ($N = 196$)、
教師分布を $p = (p_1, \dots, p_N)$ ($\sum_i p_i = 1$) とする。

$$
\mathcal{L} = \mathcal{L}_{\text{heat}} + w \, \mathcal{L}_{\text{pres}}, \qquad w = 0.5
$$

**ヒートマップの損失 (soft CE)** — バッチ $\mathcal{B}$ の平均:

$$
\mathcal{L}_{\text{heat}} = -\frac{1}{|\mathcal{B}|} \sum_{b \in \mathcal{B}} \sum_{i=1}^{N} p_{b,i} \, \log \operatorname{softmax}(z_b)_i
$$

教師分布 (物体マスクで鋭くした SteerViT):

$$
p_i = \frac{q_i \, (c_i + \varepsilon)}{\sum_j q_j \, (c_j + \varepsilon)}, \qquad \varepsilon = 0.1
$$

$q$ = SteerViT のヒートマップ (softmax 後、14×14 に縮めて正規化)、$c_i$ = パッチ $i$ が物体のマスクに覆われる割合 (0〜1)。
マスクのない VG の行は $p = q$。

**presence の損失 (BCE)** — 画像全体の「写っている」スコアと確率:

$$
s = \log \frac{1}{N} \sum_{i=1}^{N} e^{z_i}, \qquad P(\text{写っている}) = \sigma(s)
$$

$$
\mathcal{L}_{\text{pres}} = \frac{1}{|\mathcal{B}| + |\mathcal{P}|} \sum_{k \in \mathcal{B} \cup \mathcal{P}}
\operatorname{BCE}\bigl(\sigma(s_k), y_k\bigr), \qquad
\operatorname{BCE}(\sigma(s), y) = -\bigl[\, y \log \sigma(s) + (1 - y) \log (1 - \sigma(s)) \,\bigr]
$$

- $\mathcal{B}$ = 通常の学習行 (すべて $y = 1$)。
- $\mathcal{P}$ = 各マイクロバッチに足す presence の組 64 個 (presence index: 学習画像 22.3 万枚、1,217 の名前):
  2/3 が**写っていない**名前 ($y = 0$、半分はカテゴリ名、半分は別カテゴリの RefCOCO/+/g の参照表現)、
  1/3 が写っている名前 ($y = 1$)。写っていない名前は COCO / LVIS のアノテーション (LVIS の `neg_category_ids` は
  確認済みの不在)、共起フィルタをかけた VG、Mapillary の panoptic マスクから作る。
- softmax の CE は $z$ に定数を足しても変わらない (ロジット全体の高さに無関係) ので、その高さを $s$ で「写っているか」に使う。
  $\mathcal{L}_{\text{heat}}$ はヒートマップの形、$\mathcal{L}_{\text{pres}}$ は高さを決め、互いに干渉しない。

val の選択基準も同じ形: $\mathcal{L}_{\text{heat}}^{\text{val}} + 0.5 \cdot \operatorname{BCE}^{\text{val}}$ (BCE は COCO val2017 の固定の組)。

### 学習設定
- AdamW (lr 3e-4、weight decay 0.01)、cosine (エポック単位、最小 lr = 1%)、warmup なし。勾配クリップ 1.0、bf16。
- バッチ 256 × 勾配累積 2 (= 512)、**15 エポック**、RTX 4090 1 枚で 1 エポック約 2 時間 (全体約 30 時間)。
- best_model は val の L_heat + 0.5 · BCE (COCO val2017 の固定の presence の組) が最小のもの (13 エポック目)。
- 試して効かなかったもの (VG の間引き、データ拡張、warmup) は [ablation.md](ablation.md) にある。

### 既存の visual / audio prompt (比較対象)
MiniPilot を凍結し、その上に**モダリティ専用の GCA (ブロック 6〜11) とヘッド**を足して学習したもの。

| | プロンプトの符号化 | 学習するもの | 学習 |
|---|---|---|---|
| VP (`tools/train_vp.py`) | 参照の切り出し (112px) を同じ凍結 DINOv3 に通し、bbox 内のパッチ特徴を vp_connector → key / value | vp_connector、vp_gca、null トークン、vp_seg_head (563 万) | COCO + LVIS + Mapillary、10 エポック、約 5 時間 |
| AP (`tools/train_ap.py`) | FSD50K のクリップを凍結 mn10_as に通した時間方向のトークン (960 次元、約 3 個 / 秒) → ap_connector → key / value | ap_connector、ap_gca、null トークン、ap_seg_head (651 万) | 10 エポック × 12 万サンプル、約 35 分 |

損失はどちらも L_heat + 0.5 · L_pres (ネガ = 同じ画像に写っていないカテゴリの参照 / クリップ)。

**OmniPromptPilot との違い**: VP / AP はプロンプトの符号化に事前学習済みのエンコーダ (DINOv3 / mn10) を使い、
GCA もモダリティ専用に新しく学習する。OmniPromptPilot は**生のパッチ / log-mel を MiniLM に入れ**、
**テキスト用の GCA を凍結したまま共用**する。

## OmniPromptPilot のモデル

```
テキスト:  "airplane" ─ tokenizer ─────────────────────────────┐
画像:      参照の切り出し 112px ─ 16×16 パッチ ─ Conv2d ─┐       │
音声:      log-mel (128 bin) ─ Conv 3×3 s2 ×2 ─ Linear ──┤       │
                                                        ▼       ▼
                         MiniLM-L6 (注意層: 凍結・共有 / FFN: モダリティごと)
                                                        │
                    connector → DINOv3 ViT-S/16 の GCA (ブロック 6〜11) → lin_seg_head   (MiniPilot、凍結)
                                                        │
                                              14×14 パッチのヒートマップ
```

### 画像の入力 (OmniDeBERTa §3.2 と同じく生のパッチ)
- 参照物体の bbox の切り出し (VP と同じ 112px、ImageNet 正規化) を 16×16 のパッチ (7×7 = 49 個) に切り、
  `Conv2d(3, 384, 16, 16)` で 384 次元にする。初期値は DINOv3 ViT-S/16 の patch_embed。
- LayerNorm (重みの初期値 0.05、MiniLM の単語埋め込みの大きさに合わせる) のあと、学習する**行・列の位置埋め込み**
  (2 次元) と、bbox 内のパッチに **bbox 埋め込み**を足す。
- 系列は `[CLS] [IMG] p1 … p49 [/IMG] [SEP]`。

### 音声の入力 (OmniDeBERTa §3.2 と同じ前処理)
- 16 kHz、128 bin の log-mel (窓 20 ms、hop 10 ms、先頭 10 秒まで = 最大 1000 フレーム)。全クリップの平均と標準偏差で正規化する。
- `Conv2d 3×3 stride 2` を 2 段 (64 ch、GELU) → 周波数方向をまとめて `Linear` → LayerNorm。**40 ms で 1 トークン** (最大 250 トークン)。
- 系列は `[CLS] [AUD] f1 … fT [/AUD] [SEP]`。長さより後ろは attention mask で落とす。

### 共通
- `[IMG] [/IMG] [AUD] [/AUD]` は学習する埋め込み (初期値は `[SEP]` の単語埋め込み)。全トークンに**モダリティ埋め込み**を足す。
- 位置は BERT の 1 次元の位置埋め込みをそのまま使う (MiniLM は DeBERTa と違い相対位置ではないので、
  2 次元の位置は画像の stem 側の行・列の埋め込みで与える)。

### MiniLM の中
- **注意層は凍結**して全モダリティで共有する。
- **FFN (intermediate + output、LayerNorm を含む) をモダリティごとに複製**して学習する (OmniDeBERTa §3.4 の
  モダリティで固定に振り分ける FFN エキスパート)。テキストは元の FFN を通るので、**テキストの経路は一切変わらない**。

### MiniLM の後ろ
- MiniPilot (presence 版) のテキスト用の connector・GCA・lin_seg_head を**凍結したまま共用**する。
  画像用・音声用の GCA は持たない (既存の VP / AP はそれぞれ専用の GCA を持つ)。
- そのため、MiniLM が画像・音声を読んだときの出力を、テキストを読んだときと同じように GCA が扱える形にする必要がある。
  これを学習するのは MiniLM の FFN の複製と stem。

### 学習するパラメータ (1,583 万)
画像 / 音声の stem、位置・bbox・区切り・モダリティの埋め込み、MiniLM の FFN の複製 (2 モダリティ × 6 層)、蒸留用ヘッド。
DINOv3、MiniLM の注意層と元の FFN、connector、GCA、ヘッドはすべて凍結。

## データ

| | 内容 | 学習 | val |
|---|---|---|---|
| 画像プロンプト | COCO + LVIS + Mapillary の VP キャッシュ。参照は同じカテゴリの別の画像の bbox の切り出し (112px) | 574,828 targets | COCO 12,478 / LVIS 11,214 / Mapillary 7,868 |
| 音声プロンプト | FSD50K のクリップ × 対応するカテゴリの COCO / LVIS 画像 (AP キャッシュ) | 120,748 targets | AP の val (クリップは固定) |

教師ヒートマップは既存の VP / AP と同じもの: 対象画像に写っている**そのカテゴリの全インスタンスのマスク**が各パッチを覆う割合 (14×14) を正規化した分布 (Mapillary はマスクがないので bbox を塗りつぶしたもの)。SteerViT は使わない。

## 損失

![OmniPromptPilot の損失](images/omni_losses.png)

実際の例 (COCO val の飛行機の画像に、別の画像の飛行機の切り出しを入れたもの、蒸留ありの学習の 3 エポック目のモデル) で
4 つの損失を図にしたもの (`tools/vis_loss_diagram.py`)。① 196 パッチの分布を教師に合わせる、② ロジット全体の高さ s で
「写っているか」を決める (ネガ = 同じ画像に猫の切り出しを入れたもの)、③ MiniLM の出力の平均をカテゴリ名の文埋め込みに寄せる、
④ 参照の 7×7 パッチごとに DINOv3 の特徴、音声の 320 ms ごとに mn10 の特徴に寄せる。

1 ステップで画像プロンプトのバッチ (128) と音声プロンプトのバッチ (128) を使い、モダリティごとに backward して
勾配を足す。モダリティごとの損失:

$$
\mathcal{L} = \mathcal{L}^{\text{img}} + \mathcal{L}^{\text{aud}}, \qquad
\mathcal{L}^{m} = \mathcal{L}_{\text{heat}}^{m} + \lambda_{\text{pres}} \mathcal{L}_{\text{pres}}^{m}
+ \lambda_{\text{align}} \mathcal{L}_{\text{align}}^{m} + \lambda_{\text{dist}} \mathcal{L}_{\text{dist}}^{m}
$$

$\lambda_{\text{pres}} = 0.5$、$\lambda_{\text{align}} = 1.0$、$\lambda_{\text{dist}} = 1.0$ (1 回目の学習は $\lambda_{\text{dist}} = 0$)。
記号: ポジのバッチ $\mathcal{B}$ ($|\mathcal{B}| = 128$)、プロンプト $u$ (参照の切り出し or log-mel) を入れたときの
パッチのロジット $z(x, u) \in \mathbb{R}^{196}$、MiniLM の最終層の出力 $h_1, \dots, h_L$、attention mask $a_l \in \{0, 1\}$。

**L_heat (soft CE)** — 形は元の MiniPilot と同じ。教師分布 $p$ は既存の VP / AP と同じ (そのカテゴリの全インスタンスのマスクの被覆率 $c_i$ を正規化、$p_i = c_i / \sum_j c_j$):

$$
\mathcal{L}_{\text{heat}} = -\frac{1}{|\mathcal{B}|} \sum_{b \in \mathcal{B}} \sum_{i=1}^{196} p_{b,i} \, \log \operatorname{softmax}\bigl(z(x_b, u_b)\bigr)_i
$$

**L_pres (presence の BCE)** — $s(x, u) = \log \frac{1}{196} \sum_i e^{z_i(x, u)}$。ネガは**同じ画像** $x_b$ に、
写っていないカテゴリのプロンプト $\bar u_b$ を入れたもの (バッチの先頭 $|\mathcal{N}| = 64$ 件):

$$
\mathcal{L}_{\text{pres}} = \frac{1}{|\mathcal{B}| + |\mathcal{N}'|} \Bigl[\,
\sum_{b \in \mathcal{B}} -\log \sigma\bigl(s(x_b, u_b)\bigr)
+ \sum_{b \in \mathcal{N}'} -\log \bigl(1 - \sigma(s(x_b, \bar u_b))\bigr) \Bigr]
$$

$\mathcal{N}' \subseteq \mathcal{N}$ はネガのプロンプトが作れたもの (画像に写っていないカテゴリの参照 / クリップがあるもの)。

**L_align (テキスト埋め込みとの整合、OmniDeBERTa の L_cos)** — MiniLM の出力の平均プーリング:

$$
e = \frac{\bar h}{\lVert \bar h \rVert}, \quad \bar h = \frac{\sum_l a_l h_l}{\sum_l a_l}, \qquad
\mathcal{L}_{\text{align}} = \frac{1}{|\mathcal{B}|} \sum_{b \in \mathcal{B}} \bigl(1 - e_b^{\top} t_{c_b}\bigr)
$$

$t_c$ = カテゴリ $c$ の名前 (例: "airplane") を元の凍結 MiniLM (テキストの経路) に通した文埋め込み (平均プーリング、
L2 正規化)。sentence-transformers の文埋め込みと同じ形。ポジのみ。

**L_dist (教師特徴の蒸留、OmniDeBERTa §4.1 の教師特徴の予測に相当)** — 2 回目の学習から。ポジのみ。

画像: MiniLM の画像トークン $h_{2+j}$ ($j = 1, \dots, 49$、7×7 パッチ) を Linear $W_{\text{img}}$ で写し、凍結 DINOv3 に
**同じ参照の切り出し**を通した最終層のパッチ特徴 $f_j \in \mathbb{R}^{384}$ に寄せる:

$$
\mathcal{L}_{\text{dist}}^{\text{img}} = \frac{1}{|\mathcal{B}|} \sum_{b} \frac{1}{49} \sum_{j=1}^{49}
\Bigl(1 - \cos\bigl(W_{\text{img}} h_{b, 2+j},\; f_{b,j}\bigr)\Bigr)
$$

音声: MiniLM の音声トークン (40 ms ごと) を 8 個ずつ平均 (= 320 ms) して Linear $W_{\text{aud}}$ で写し、mn10 の
トークン $g_k \in \mathbb{R}^{960}$ (320 ms ごと) に寄せる。$S_k = \{\, l : \lfloor l / 8 \rfloor = k,\; a_l = 1 \,\}$:

$$
\mathcal{L}_{\text{dist}}^{\text{aud}} = \frac{\sum_b \sum_{k \in K_b} \Bigl(1 - \cos\bigl(W_{\text{aud}} \tfrac{1}{|S_k|}\sum_{l \in S_k} h_{b,l},\; g_{b,k}\bigr)\Bigr)}{\sum_b |K_b|}
$$

$K_b$ = 教師のトークンがあり、$S_k$ が空でない $k$。mn10 のトークン $k$ は log-mel のフレーム $[32k, 32k + 32)$ に対応する
(トークン数 = ceil(フレーム数 / 32) が 98.9% のクリップで一致)。時間方向の切り出しの始まりを 32 フレームの倍数にして揃える。

入力は生のパッチ / log-mel のままで、DINOv3 と mn10 は学習時の教師としてだけ使う。$W_{\text{img}}$、$W_{\text{aud}}$ も
学習時だけ使い、推論では使わない。

**val の選択基準**: $\mathcal{L}_{\text{heat}}^{\text{val}} + 0.5 \cdot \operatorname{BCE}^{\text{val}}$ を画像 (VP のキャッシュ 3 つの平均) と
音声で計算し、best_model は合計、best_image / best_audio はそれぞれが最小のもの (L_align、L_dist は使わない)。

### 損失の対応

| | 元の MiniPilot | 既存 VP / AP | OmniPromptPilot |
|---|---|---|---|
| L_heat の教師 | SteerViT × 物体マスク | そのカテゴリの全インスタンスのマスクの被覆率 | VP / AP と同じ |
| L_pres | テキストの組 (presence index)、w = 0.5 | 同じ画像に写っていないカテゴリの参照 / クリップ、w = 0.5 | VP / AP と同じ |
| L_align | — | — | カテゴリ名の文埋め込みとの 1 − cos、λ = 1.0 |
| L_dist | — | — | DINOv3 / mn10 の特徴との 1 − cos、λ = 1.0 (2 回目) |

## 拡張・学習設定

- 画像: 参照を 1/2 の確率で左右反転 (VP と同じ)。
- 音声: 時間方向のランダムな区間 (元の 30〜100%、始まりは 320 ms の倍数) と、SpecAugment 風の時間マスク (最大 10% × 2) と周波数マスク (最大 16 bin × 2)。
- AdamW (lr 3e-4、weight decay 0.01)、warmup 500 step → cosine。勾配クリップ 1.0。bf16 autocast。
- 10 エポック × 2,000 ステップ。RTX 4090 1 枚で 1 ステップ約 0.65 秒、全体で約 4 時間。GPU メモリ約 15 GB。
- チェックポイント: `best_model.pth` (画像 + 音声の val loss の合計が最小)。2 回目からは `best_image.pth` (画像の val loss が最小) と `best_audio.pth` (音声の val loss が最小) も保存し、評価はそれぞれで行う。

## 結果

### 1 回目: 蒸留なし (`result/ckpts_omni`、best = 5 エポック目)

画像プロンプト (val):

| | COCO PA / AHP / AUROC | LVIS PA / AHP / AUROC | Mapillary PA / AHP / AUROC |
|---|---|---|---|
| Omni best (ep 5) | 69.1 / 64.4 / 86.2 | 56.9 / 52.4 / 81.2 | 55.9 / 56.9 / 81.3 |
| Omni 最終 (ep 10) | 72.1 / 67.7 / 89.1 | 60.3 / 56.1 / 84.2 | 58.8 / 59.6 / 83.6 |
| 既存 VP (DINOv3 特徴 + 専用 GCA) | 83.3 / 79.9 / 97.0 | 75.2 / 71.9 / 94.0 | 67.1 / 68.5 / 92.1 |

音声プロンプト (FSD50K の eval クリップ):

| | PA / AHP | macro PA / AHP | AUROC |
|---|---|---|---|
| Omni best (ep 5) | 78.3 / 78.2 | 63.3 / 64.1 | 85.9 |
| 既存 AP (mn10 + 専用 GCA) | 84.2 / 81.0 | 74.4 / 70.4 | 93.2 |

分かったこと:
- 仕組みとしては動く。1 つの MiniLM-L6 にテキスト・生の画像パッチ・log-mel のどれでも入れられ、凍結したテキスト用の GCA でヒートマップが出る。
- **画像は学習不足**: 10 エポック目まで伸び続けた。写っていない物体への反応 (presence) が弱い (猫の画像に airplane の参照で σ(s) = 0.48)。
- **音声は過学習**: 3〜5 エポック目が最良で、その後は val が下がった (クリップが少ない)。
- 合計の val loss で best を選ぶと音声に合わせたエポックになり、画像には最良でない。

### 2 回目: 蒸留あり (`result/ckpts_omni_distill`)

`best_image.pth` は 10 エポック目、`best_audio.pth` は 1 エポック目 (どちらも val loss で選択)。

画像プロンプト (val、`best_image.pth`):

| | COCO PA / AHP / AUROC | LVIS PA / AHP / AUROC | Mapillary PA / AHP / AUROC |
|---|---|---|---|
| 1 回目 最終 (ep 10) | 72.1 / 67.7 / 89.1 | 60.3 / 56.1 / 84.2 | 58.8 / 59.6 / 83.6 |
| **2 回目 (ep 10)** | **73.0 / 68.1 / 89.5** | **61.7 / 56.8 / 84.7** | **59.6 / 60.3 / 85.1** |
| 既存 VP | 83.3 / 79.9 / 97.0 | 75.2 / 71.9 / 94.0 | 67.1 / 68.5 / 92.1 |

音声プロンプト (FSD50K の eval クリップ、`best_audio.pth`):

| | PA / AHP | macro PA / AHP | AUROC |
|---|---|---|---|
| 1 回目 best (ep 5) | 78.3 / 78.2 | 63.3 / 64.1 | 85.9 |
| 2 回目 (ep 1) | 77.6 / 75.8 | 67.6 / 64.7 | 85.1 |
| 既存 AP | 84.2 / 81.0 | 74.4 / 70.4 | 93.2 |

分かったこと:
- **画像は蒸留で少し良くなった**: 同じ 10 エポック目どうしで、3 データセットとも PA が +0.8〜1.4、AUROC が +0.4〜1.5。まだ 10 エポック目まで伸び続けており、学習不足は残る。
- **音声ははっきりとは良くならなかった**: val loss が最小だったのは 1 エポック目で、macro PA は上がったが PA / AHP / AUROC は 1 回目より少し下。val の指標は 4 エポック目が最良 (PA 79.1、AUROC 87.2) だが、val loss は 2 エポック目以降、1 エポック目より下がらなかった。クリップ数が少ないための過学習が主な原因と考えられる。
- 既存の VP / AP との差はまだ大きい (画像で PA −7〜14、音声で −7)。

### 3 回目: 音声の学習データを生成して足す (`result/run_gen_audio.sh`)

テキストから音を作るモデル AudioLDM2 (`cvssp/audioldm2`) で、28 カテゴリそれぞれの説明文 (「a dog barking」など
4〜10 通り、`tools/gen_audio.py` の `PROMPTS`) から 4〜10 秒の音を 200 本ずつ、計 5,600 本生成した。
凍結した mn10 で、そのカテゴリに対応する AudioSet クラスの確率を出し、実際の train クリップの確率の下位 20% 以上の
ものだけを残した (mn10 が実際の音にも低い確率しか出さないカテゴリがあるので、しきい値はカテゴリごと)。
残ったのは 3,217 本 (人・犬・鳥・乗り物・楽器はよく残り、鍵 1 本、はさみ 21 本、カメラ 29 本、電子レンジ 41 本と、
道具や家電の音はうまく作れなかった)。生成クリップは train にだけ足し、val / eval は実際の FSD50K のクリップのまま。

比べるため、どちらも音声だけを同じ設定 (蒸留あり、10 エポック × 2000 step) で学習した (`--audio-only`)。
評価は音声の val loss が最小のチェックポイント。

音声プロンプト (FSD50K の eval クリップ):

| | PA / AHP | macro PA / AHP | AUROC |
|---|---|---|---|
| 実際の音だけ (best = ep 1) | 77.5 / 75.5 | 67.0 / 63.4 | 84.1 |
| **実際の音 + 生成 3,217 本 (best = ep 2)** | **80.4 / 78.1** | **68.1 / 65.6** | **87.2** |
| 1 回目 (蒸留なし、画像と一緒に学習) | 78.3 / 78.2 | 63.3 / 64.1 | 85.9 |
| 既存 AP | 84.2 / 81.0 | 74.4 / 70.4 | 93.2 |

分かったこと:
- 生成した音を足すと、eval クリップで PA +3.0、AHP +2.6、AUROC +3.1 (同じ設定の「実際の音だけ」と比べて)。
  Omni の音声ではこれまでで最良で、既存 AP との差は PA で −6.8 から −3.8 に縮んだ。
- val loss が最小のエポックが 1 → 2 に後ろへずれた。過学習は遅れたが、3 エポック目以降はやはり val loss が上がる。
- 生成の質はカテゴリで大きく違う。道具や家電はほとんど残らなかったので、説明文を増やす、別の生成モデルを使う、などの余地がある。
- AudioLDM2 の重みは非商用ライセンス。生成した音とそれで学習したモデルを外に出す前に確認が要る。

#### 生成本数を増やす (`result/run_gen_audio600.sh`)

カテゴリごとに 600 本 (200 本に 400 本を追加) に増やし、同じふるい方・同じ設定で学習した。残ったのは 16,800 本中 9,585 本
(train の 41%。200 本版は 3,217 本、19%)。

| 生成 (残った本数) | eval クリップ PA / AHP | macro PA / AHP | AUROC | val loss 最小 |
|---|---|---|---|---|
| なし | 77.5 / 75.5 | 67.0 / 63.4 | 84.1 | 3.990 (ep 1) |
| 200 本 / カテゴリ (3,217) | **80.4 / 78.1** | 68.1 / **65.6** | **87.2** | **3.907** (ep 2) |
| 600 本 / カテゴリ (9,585) | 78.8 / 76.9 | **68.7** / 65.4 | 86.0 | 3.913 (ep 2) |

- 3 倍に増やしても良くならず、PA / AUROC は 200 本版より下がった (macro PA だけ +0.6)。どちらも生成なしよりは良い。
- 生成クリップが train の 4 割になり、実際の音より生成の音に合わせて学習が進んだ可能性がある。本数ではなく、1 バッチの中の
  生成クリップの割合を決めて混ぜる方が良いかもしれない。
- seed 1 つずつの比較なので、200 本版と 600 本版の差 (PA 1.6) はばらつきの範囲かもしれない。

### 4 回目: 画像だけを 20 エポック学習する (`result/run_omni_img20.sh`)

2 回目 (蒸留あり) は画像が 10 エポック目まで伸び続けていたので、画像だけを (`--image-only`、音声のバッチを飛ばす。
1 step 0.37 秒) 同じ設定で 20 エポック学習した。best_image は 20 エポック目。

画像プロンプト (val):

| | COCO PA / AHP / AUROC | LVIS PA / AHP / AUROC | Mapillary PA / AHP / AUROC |
|---|---|---|---|
| 2 回目 (画像 + 音声、10 エポック) | 73.0 / 68.1 / 89.5 | 61.7 / 56.8 / 84.7 | 59.6 / 60.3 / 85.1 |
| **4 回目 (画像だけ、20 エポック)** | **75.2 / 70.9 / 91.7** | **64.3 / 60.1 / 86.5** | **61.6 / 62.5 / 86.2** |
| 既存 VP | 83.3 / 79.9 / 97.0 | 75.2 / 71.9 / 94.0 | 67.1 / 68.5 / 92.1 |

- 3 データセットとも PA が +2.0〜2.6、AUROC が +1.1〜2.2。
- 17 エポック目以降はほぼ横ばい (cosine で学習率が下がりきる) で、同じ設定のまま長くしても伸びしろは小さい。
- 既存 VP との差は PA で COCO −8.1、LVIS −10.9、Mapillary −5.5。残りの差には、出力の蒸留や画像用の GCA など設定以外の変更が要る。

### 5 回目: 画像の入口を畳み込みにする (`result/run_omni_img20_conv.sh`)

画像側は train の heat 損失 (3.60) と val 損失 (3.86) が近く、学習しきれていない (容量不足) と見て、入口だけを変えた。
16×16 のパッチを 1 回の Conv で埋め込む (DINOv3 で初期化) 代わりに、Conv3×3 stride 2 を 4 段
(48→96→192→384 ch、BN + ReLU) 重ねてから 1×1 Conv で 384 次元にする (Xiao et al. 2021 の conv stem、乱数初期化、
`--img-stem conv`)。出力の格子は同じ 7×7 で、それ以外は 4 回目と同じ (画像だけ、20 エポック)。学習するパラメータは
15.83M → 16.56M。best_image は 19 エポック目。

画像プロンプト (val):

| 入口 | COCO PA / AHP / AUROC | LVIS PA / AHP / AUROC | Mapillary PA / AHP / AUROC |
|---|---|---|---|
| パッチ (4 回目) | 75.2 / 70.9 / 91.7 | 64.3 / 60.1 / 86.5 | 61.6 / 62.5 / 86.2 |
| **畳み込み (5 回目)** | **77.2 / 72.9 / 93.4** | **65.9 / 61.9 / 87.8** | **63.4 / 63.8 / 88.0** |
| 既存 VP | 83.3 / 79.9 / 97.0 | 75.2 / 71.9 / 94.0 | 67.1 / 68.5 / 92.1 |

- 3 データセットとも PA +1.6〜2.0、AUROC +1.3〜1.8。乱数初期化なのに 1 エポック目から上で、差は最後まで縮まらなかった。
- 既存 VP との差は PA で COCO −6.1、LVIS −9.3、Mapillary −3.7。
- 音声側は学習していない。パッチ入口で学習した音声のチェックポイント (ao_gen) は画像の入口の重みの形が違うので、そのままでは一緒に読めない。

### 6 回目: 参照画像を 224 にする (`result/run_omni_img20_conv224.sh`)

5 回目 (畳み込みの入口) の参照の切り出しを 112 → 224 にした (`--ref-size 224`)。切り出しは元画像から 224px で
保存してあるので、これまで縮小で捨てていた細部を使えるようになる。入口は stride 2 を 5 段 (32 倍、ch 48→96→192→384→384)
にしてトークンは 7×7 のまま (MiniLM と GCA の計算は同じ)。蒸留先の DINOv3 のパッチ特徴 (224 だと 14×14) は平均して 7×7 に
合わせる。それ以外は 5 回目と同じ (画像だけ、20 エポック)。1 step 0.34 → 0.39 秒、学習するパラメータ 16.56M → 17.89M。
best_image は 20 エポック目。

画像プロンプト (val):

| 参照 | COCO PA / AHP / AUROC | LVIS PA / AHP / AUROC | Mapillary PA / AHP / AUROC |
|---|---|---|---|
| パッチの入口、112 (4 回目) | 75.2 / 70.9 / 91.7 | 64.3 / 60.1 / 86.5 | 61.6 / 62.5 / 86.2 |
| 畳み込みの入口、112 (5 回目) | 77.2 / 72.9 / 93.4 | 65.9 / 61.9 / 87.8 | 63.4 / 63.8 / 88.0 |
| **畳み込みの入口、224 (6 回目)** | **78.0 / 73.8 / 94.0** | **66.9 / 63.0 / 88.8** | **63.8 / 64.5 / 88.6** |
| 既存 VP | 83.3 / 79.9 / 97.0 | 75.2 / 71.9 / 94.0 | 67.1 / 68.5 / 92.1 |

- 5 回目より PA +0.4〜1.1、AUROC +0.6〜1.0。4 エポック目まではほぼ同じで、5 エポック目から差が開いた。
- 差は C (入口を畳み込みに、PA +1.6〜2.0) より小さい。足した 1 段 (パラメータ +1.3M) の効果と解像度の効果は分けていない。
- 既存 VP との差は PA で COCO −5.3、LVIS −8.3、Mapillary −3.4。

### 確認: 同じ val をテキストプロンプト (カテゴリ名) で評価すると

align はプロンプトをカテゴリ名の文埋め込みに寄せる学習なので、カテゴリ名のテキストプロンプトの精度が一つの目安になる。
同じベース (ckpts_minipilot_presence)、同じ val、同じネガで評価した結果
(`result/ckpts_vp_mix_crop112_presence/logs/eval_text_*.json`、train_vp.py の `--text-baseline`):

| プロンプト | COCO PA / AHP / AUROC | LVIS PA / AHP / AUROC | Mapillary PA / AHP / AUROC |
|---|---|---|---|
| テキスト (カテゴリ名) | 86.6 / 76.7 / 98.8 | 81.9 / 69.2 / 96.3 | 53.9 / 53.7 / 84.3 |
| Omni 画像 (6 回目) | 78.0 / 73.8 / 94.0 | 66.9 / 63.0 / 88.8 | 63.8 / 64.5 / 88.6 |
| 既存 VP | 83.3 / 79.9 / 97.0 | 75.2 / 71.9 / 94.0 | 67.1 / 68.5 / 92.1 |

- COCO と LVIS では、Omni の画像はテキストより PA で 8.6 / 15.0 低い。テキストに寄せる余地がまだ大きく、
  共有の GCA の前 (MiniLM の中) を強くする方向に伸びしろがある。
- Mapillary ではテキストより PA で 9.9 高い。カテゴリ名ではうまく伝わらない物体を、画像は伝えられている。
  ここでカテゴリ名に寄せすぎると上限が下がるおそれがある。

### 7 回目: MiniLM の attention に画像だけの LoRA を足す (`result/run_omni_img20_conv224_lora.sh`)

GCA / connector / ヘッドはテキストと共有のまま、MiniLM の 6 層の attention (q / k / v / 出力の Linear) に、画像を入れたとき
だけ足す LoRA (rank 32、alpha 64、B は 0 で初期化) を加えた (`--lora-rank 32`)。テキストのときは元の MiniLM のままなので、
align の目標 (カテゴリ名の文埋め込み) は変わらない。それ以外は 6 回目と同じ。学習するパラメータ 17.89M → 18.48M。
best_image は 20 エポック目。

| | COCO PA / AHP / AUROC | LVIS PA / AHP / AUROC | Mapillary PA / AHP / AUROC |
|---|---|---|---|
| 6 回目 (LoRA なし) | 78.0 / 73.8 / 94.0 | 66.9 / 63.0 / 88.8 | 63.8 / 64.5 / 88.6 |
| 7 回目 (LoRA あり) | 78.2 / 73.9 / 94.0 | 67.1 / 63.2 / 88.7 | 64.0 / 64.7 / 89.1 |
| テキスト (カテゴリ名) | 86.6 / 76.7 / 98.8 | 81.9 / 69.2 / 96.3 | 53.9 / 53.7 / 84.3 |

- 差は PA +0.1〜0.3 で、seed 1 つのばらつきの範囲。
- 最後のエポックの train の損失もほぼ同じ (heat 3.515 → 3.512、align 0.222 → 0.219)。attention を画像向けに動かせるように
  しても学習の損失が下がらないので、MiniLM の attention は今の差の原因ではない。

### 8 回目: 画像用の GCA を足す (`result/run_omni_img20_conv224_gca.sh`)

6 回目 (LoRA なし) に、テキスト用の GCA を複製した画像用の GCA を足して学習した (`--img-gca`)。画像を入れたときだけ
この複製を使い、テキストのときは元の凍結した GCA のまま。connector とヘッドはテキストと共有のまま (凍結)。
学習するパラメータ 17.89M → 22.33M、1 step 0.39 → 0.48 秒。best_image は 19 エポック目。

| | COCO PA / AHP / AUROC | LVIS PA / AHP / AUROC | Mapillary PA / AHP / AUROC |
|---|---|---|---|
| 6 回目 (共有の GCA) | 78.0 / 73.8 / 94.0 | 66.9 / 63.0 / 88.8 | 63.8 / 64.5 / 88.6 |
| 7 回目 (+ LoRA) | 78.2 / 73.9 / 94.0 | 67.1 / 63.2 / 88.7 | 64.0 / 64.7 / 89.1 |
| **8 回目 (画像用の GCA)** | **79.8 / 76.5 / 94.8** | **69.6 / 66.2 / 89.8** | **66.0 / 67.4 / 89.3** |
| 既存 VP | 83.3 / 79.9 / 97.0 | 75.2 / 71.9 / 94.0 | 67.1 / 68.5 / 92.1 |
| テキスト (カテゴリ名) | 86.6 / 76.7 / 98.8 | 81.9 / 69.2 / 96.3 | 53.9 / 53.7 / 84.3 |

- 6 回目より PA +1.8〜2.7、AHP +2.7〜3.2、AUROC +0.5〜1.0。LoRA (MiniLM の attention) と違い、train の heat も下がった
  (3.515 → 3.387)。一方で align (0.222 → 0.221) はほぼ同じで、テキストの文埋め込みへの寄り方は変わらない。
  平均した文埋め込みではなく、GCA が読むトークン列の側にテキストとのずれがあり、それを GCA の側で吸収していると見られる。
- 既存 VP との差は PA で COCO −3.5、LVIS −5.6、Mapillary −1.2。COCO の AHP はテキストとほぼ同じ (76.5 vs 76.7)。
- ただし GCA をテキストと共有しなくなるので、「テキストと同じ GCA / ヘッドを通す」という最初の形ではなくなる
  (共有するのは MiniLM の attention、connector、ヘッド)。

### 9 回目: 音声にも音声用の GCA を足す (`result/run_omni_ao_gen_gca.sh`)

8 回目と同じように、テキスト用の GCA を複製した音声用の GCA を足した (`--aud-gca`)。音声の設定は 3 回目の生成 200 本版
(ckpts_omni_ao_gen、音声だけ、10 エポック) と同じ。画像側の構成は 8 回目と揃え、評価では 8 回目の best_image と
1 つのモデルで組み合わせる (画像の結果は 8 回目と同じ)。best_audio は 1 エポック目。

FSD50K eval クリップ:

| | PA / AHP | macro PA / AHP | AUROC | val loss 最小 |
|---|---|---|---|---|
| 3 回目 (共有の GCA、生成 200 本) | **80.4** / 78.1 | 68.1 / 65.6 | **87.2** | 3.907 (ep 2) |
| 9 回目 (音声用の GCA) | 77.5 / 77.6 | **70.4 / 68.1** | 85.6 | **3.800** (ep 1) |
| 既存 AP | 84.2 / 81.0 | 74.4 / 70.4 | 93.2 | |

- val loss は下がった (3.907 → 3.800) が、eval クリップでは macro PA / AHP が +2.3 / +2.5、PA / AUROC は −2.9 / −1.6 と分かれた。
- 過学習が早まった。val loss は 1 エポック目が最小で、その後は上がり続ける (10 エポック目 4.59)。train の heat は
  3.57 → 2.95 と下がり続けるので、GCA の 4.4M パラメータを音声の少ないデータ (train 13,615 + 生成 3,217 クリップ) が支えきれていない。
- 画像 (train 57 万件) では効いた GCA の複製が、音声では過学習の原因にもなっている。音声側で使うなら、学習率を下げる、
  GCA の一部 (ゲートなど) だけ学習する、などの制限が要りそう。

### 採用した構成: GCA はテキストと共有

画像用 / 音声用の GCA (8 回目、9 回目) は使わず、3 つのプロンプトすべてで MiniPilot のテキスト用の GCA と seg head を共有する。
画像 = 6 回目 (conv の入口 + 参照 224、ckpts_omni_img20_conv224/best_image.pth)、
音声 = 3 回目の生成 200 本版 (ckpts_omni_ao_gen/best_audio.pth) を 1 つのモデルで評価する (`result/run_omni_eval_shared.sh`)。

- 音声のチェックポイントは patch の入口 (112) で学習したので、画像の入口の重みの形が 6 回目と違う。音声の経路は画像の入口を
  使わないので、`train_omni.py` の読み込みは、形が違うときに音声のチェックポイントの `img_*` を読まずに残す。
  これで 6 回目の画像 (PA 78.0 / 66.9 / 63.8) と 3 回目の音声 (eval クリップ PA 80.4、AHP 78.1、AUROC 87.2) がそのまま再現した。
- 6 回目と同じ構成 (`--img-stem conv --ref-size 224`) で音声を学習し直したもの (`result/run_omni_ao_gen_conv224.sh`) は、
  best ep 2 で eval クリップ PA 78.1 / AHP 77.0、macro PA 65.9 / AHP 64.6、AUROC 85.9。音声の経路の初期値の乱数が変わるだけなので、
  音声の数値は実行ごとに 2pt ほどぶれる。[results.md](results.md#omni-prompt-experimental) には 3 回目のチェックポイントの数値を載せ、このぶれも書いた。
