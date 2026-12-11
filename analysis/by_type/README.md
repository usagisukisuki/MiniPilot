# 表現の種類ごとの SteerViT との差 (RefCOCO / RefCOCO+ / RefCOCOg)

`tools/eval_by_type.py` で、referring expression を種類に分けて SteerViT と MiniPilot (deep6_h8 = GCA 6–11、8 ヘッド。deep6 = 4 ヘッド) の PA / AHP を比べた。実行日 2026-12-08。

- 1 サンプルに 1 つの表現を固定し (`fix_text=True`)、両モデルに同じ表現を入れている。test.py は表現をランダムに選ぶので、全体の数値は README の表と少しずれる (RefCOCO val の h8 PA は 88.6 → 88.2)。
- 種類 (重なりあり): spatial = 位置語 (left, right, top, behind, …) を含む / no_spatial = 含まない / color = 色の語を含む / clothing = 服・身につけるものの語を含む / short = 2 語以下 / long = 6 語以上。
- 全数値は `run.log`、`summary.json`、サンプルごとの結果は `per_sample.json`。

## split をまとめた結果 (Δ = MiniPilot − SteerViT、pt)

| データ | 種類 | n | SteerViT PA | h8 ΔPA | SteerViT AHP | h8 ΔAHP |
|---|---|---:|---:|---:|---:|---:|
| RefCOCO | all | 7596 | 87.1 | +0.7 | 79.8 | −3.8 |
| | spatial | 5072 | 86.6 | +1.4 | 77.4 | −3.5 |
| | no_spatial | 2524 | 88.0 | −0.7 | 84.6 | −4.2 |
| | color | 1802 | 87.9 | +2.1 | 85.3 | −3.8 |
| | short | 2709 | 90.0 | +2.4 | 84.3 | −2.5 |
| | **long** | 1148 | 79.9 | **−3.2** | 71.3 | **−6.0** |
| RefCOCO+ | all | 7578 | 79.6 | −2.9 | 74.3 | −6.1 |
| | spatial | 1342 | 71.8 | −5.4 | 64.6 | −7.5 |
| | no_spatial | 6236 | 81.2 | −2.3 | 76.4 | −5.8 |
| | color | 2710 | 83.4 | −1.0 | 80.0 | −5.2 |
| | short | 2881 | 86.2 | +0.3 | 83.1 | −4.9 |
| | **long** | 1262 | 68.6 | **−7.6** | 60.8 | **−7.5** |
| RefCOCOg val | all | 2573 | 84.2 | −2.6 | 78.0 | −4.9 |
| | long | 1978 | 84.1 | −3.0 | 78.0 | −5.4 |
| | short | 63 | 90.5 | +1.6 | 81.5 | −3.8 |

## 所見

- **PA の差は長い表現で出ている**: 2 語以下の短い表現では、h8 は 3 データセットとも SteerViT と同等以上 (RefCOCO +2.4、RefCOCO+ +0.3、RefCOCOg +1.6pt)。6 語以上では RefCOCO −3.2、RefCOCO+ −7.6、RefCOCOg −3.0pt 低い。RefCOCOg は 77% が長い表現なので、全体の差もここから来ている。複数の手がかりを組み合わせる (「赤い服を着て傘を持っている人」のような) 表現の理解が弱い。
- **位置語・色の語そのものは弱点ではない**: RefCOCO の spatial は +1.4pt、color は +2.1pt で SteerViT より高い。RefCOCO+ の spatial (−5.4pt) は、位置語を禁止したデータセットに残った位置語で、長い表現と重なりが大きい。左右反転の拡張や位置埋め込みの優先度は下がる。
- **AHP は表現の種類によらず 2.5–7.5pt 低い**: PA が SteerViT より高い短い表現でも AHP は −2.5pt (RefCOCO)。どこを指すかは合っていても、ヒートマップの質量が bbox の外に広がっている。グリッドの粗さ (14×14 と 24×24) か、ヒートマップの鋭さ (温度) の違いと考えられる。softmax の温度を下げても argmax (PA) は変わらないので、温度で AHP がどれだけ戻るかは評価だけで確かめられる。
- **4 → 8 ヘッドの改善も長い表現に効いている**: deep6 → h8 で RefCOCO long −5.6 → −3.2pt、RefCOCO+ spatial −6.6 → −5.4pt。

## 次に試すことへの示唆

- 長い表現の理解: テキスト側の表現力 (MiniLM-L6 → より大きいテキストエンコーダ、または connector を MLP にする)、GCA の容量 (内部次元を広げる) が候補。長い表現での差が縮むかで効果を判断できる。
- AHP: 評価時の温度スケーリングで AHP の差のうちどれだけが鋭さによるものかを確かめる (学習不要)。
