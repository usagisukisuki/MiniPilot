# MiniPilot ablation

How MiniPilot got from the first DINOv3 + MiniLM-L6 model to the current one, step by step. The final numbers are in the [results page](results.md); this page keeps every intermediate model, the pilots, the options that did not help, and the analyses behind each decision.

All numbers are from the referring localization evaluation (`test.py` / `test.sh`, best-val-loss checkpoint). Values are in %; bold marks the best value in each column among the small models (excluding SteerViT).

- **PA** (Pointing Accuracy): fraction of samples where the center of the heatmap's argmax patch falls inside the GT bbox (↑)
- **AHP** (Avg Heatmap Precision): fraction of heatmap mass inside the GT bbox (↑)
- **PA_wrong**: PA when the text prompts are shuffled. The larger the gap to PA, the more the model relies on the text to localize

## Models

All MiniPilot variants use a frozen DINOv3 ViT-S/16 and a frozen MiniLM-L6, and are trained on `--dataset steervit` (RefCOCO/+/g, VG, LVIS, Mapillary; no GQA). Each row adds one change to the row above it.

| Model | Change | Flags | Epochs (best) |
|---|---|---|---|
| MiniPilot (steervit data) | bbox teacher | `--teacher bbox` | 30 (12) |
| MiniPilot (steervit data, distill) | SteerViT heatmap as the teacher, from a precomputed cache | `--teacher steervit --teacher-cache …` (val `--max-val 30000`) | stopped in 27 (13) |
| MiniPilot (steervit data, distill, GCA fix) | GCA before each block's self-attention as in SteerViT, text padding masked | `--gca-pos pre --gca-mask` | 15 (15) |
| MiniPilot (steervit data, distill, GCA 6–11) | GCA only in blocks 6–11 (half the GCA parameters) | `--gca-blocks 6-11` | 15 (15) |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads) | 8 heads of 48 dims instead of 4 of 96 (same parameters) | `--gca-heads 8` | 15 (14) |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads, MLP connector) | connector Linear → MLP 384→1536→GELU→384 (+1.03M) | `--connector mlp` | 15 (11) |
| MiniPilot (MLP connector + mask-sharpened teacher) | teacher q' ∝ q_SteerViT · (mask coverage + 0.1); VG keeps q_SteerViT | `--mask-cache … --mask-eps 0.1` | 15 (11) |
| **MiniPilot** (+ presence loss) | + BCE(σ(log mean exp z), y) on present / absent image–text pairs (w = 0.5, 64 pairs per micro-batch) | `--presence-index … --presence-weight 0.5 --presence-batch 64` | 15 (13) |

NanoPilot (ViT-Tiny/16 + MiniLM-L6) is trained with `--teacher bbox --dataset all --epochs 30` (RefCOCO/+/g, VG, GQA). SteerViT is the original pretrained model (`steervit_dinov2_base.pth`, 336px input, 24×24 grid) evaluated with the same script.

## Results

### PA (%)

| Model | RefCOCO val | RefCOCO testA | RefCOCO testB | RefCOCO+ val | RefCOCO+ testA | RefCOCO+ testB | RefCOCOg val | VG val | GQA val |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SteerViT (original) | 87.9 | 89.6 | 85.3 | 80.4 | 86.3 | 74.3 | 84.2 | 71.1 | 53.0 |
| MiniPilot (steervit data) | 81.3 | 82.8 | 77.5 | 66.6 | 74.1 | 59.9 | 75.2 | 67.7 | 53.7 |
| MiniPilot (steervit data, distill) | 82.9 | 85.6 | 80.1 | 71.3 | 76.5 | 62.1 | 79.3 | 67.3 | 53.8 |
| MiniPilot (steervit data, distill, GCA fix) | 87.1 | 90.0 | 83.1 | 75.1 | 82.1 | 66.3 | 81.2 | 71.6 | 58.7 |
| MiniPilot (steervit data, distill, GCA 6–11) | 87.7 | 90.0 | 85.0 | 76.7 | 83.5 | 68.7 | 81.0 | 71.9 | 58.7 |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads) | 88.6 | 90.4 | 85.0 | 77.0 | 83.2 | 69.6 | 81.2 | 72.2 | 58.8 |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads, MLP connector) | 88.4 | 90.3 | 85.6 | 78.6 | 84.7 | 70.8 | 82.6 | 73.0 | 58.7 |
| MiniPilot (MLP connector + mask-sharpened teacher) | 90.5 | 92.1 | **89.0** | 80.3 | 86.1 | **74.2** | **85.2** | 72.9 | 58.7 |
| **MiniPilot** (+ presence loss) | **91.3** | **92.7** | 88.8 | **80.9** | **87.0** | 73.7 | 85.0 | **73.1** | **59.0** |
| NanoPilot | 79.0 | 79.4 | 77.6 | 64.5 | 69.4 | 58.5 | 71.4 | 64.9 | 51.7 |

### AHP (%)

| Model | RefCOCO val | RefCOCO testA | RefCOCO testB | RefCOCO+ val | RefCOCO+ testA | RefCOCO+ testB | RefCOCOg val | VG val | GQA val |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SteerViT (original) | 80.1 | 84.2 | 75.4 | 74.9 | 82.2 | 66.5 | 78.0 | 61.6 | 47.9 |
| MiniPilot (steervit data) | 68.2 | 70.4 | 66.1 | 57.9 | 63.0 | 51.7 | 66.0 | 51.9 | 41.0 |
| MiniPilot (steervit data, distill) | 68.3 | 72.2 | 64.7 | 61.0 | 66.9 | 53.1 | 68.6 | 52.2 | 40.5 |
| MiniPilot (steervit data, distill, GCA fix) | 75.1 | 79.4 | 70.3 | 67.0 | 74.0 | 58.3 | 71.8 | 60.4 | 50.3 |
| MiniPilot (steervit data, distill, GCA 6–11) | 75.5 | 80.0 | 71.0 | 67.9 | 74.9 | 59.6 | 72.1 | 60.6 | 50.4 |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads) | 76.2 | 80.4 | 71.4 | 68.5 | 75.5 | 60.1 | 73.0 | 60.8 | 50.6 |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads, MLP connector) | 76.3 | 80.3 | 71.8 | 70.0 | 76.6 | 62.0 | 73.8 | 61.3 | 50.2 |
| MiniPilot (MLP connector + mask-sharpened teacher) | 83.9 | 86.8 | 80.9 | 73.7 | 80.0 | **66.5** | 76.7 | 61.3 | 51.2 |
| **MiniPilot** (+ presence loss) | **84.4** | **87.3** | **81.3** | **74.3** | **80.6** | **66.5** | **77.0** | **61.5** | **51.4** |
| NanoPilot | 67.3 | 68.2 | 66.4 | 54.3 | 57.6 | 50.0 | 59.5 | 53.6 | 44.8 |

### PA_wrong (%)

| Model | RefCOCO val | RefCOCO testA | RefCOCO testB | RefCOCO+ val | RefCOCO+ testA | RefCOCO+ testB | RefCOCOg val | VG val | GQA val |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SteerViT (original) | 26.0 | 28.7 | 29.2 | 28.1 | 28.8 | 30.5 | 32.6 | 23.5 | 18.2 |
| MiniPilot (steervit data) | 21.5 | 26.6 | 22.9 | 24.7 | 25.8 | 25.0 | 31.4 | 23.6 | 17.8 |
| MiniPilot (steervit data, distill) | 20.9 | 24.4 | 21.7 | 23.1 | 26.5 | 24.6 | 31.6 | 23.1 | 17.8 |
| MiniPilot (steervit data, distill, GCA fix) | 21.4 | 24.8 | 23.7 | 24.7 | 26.0 | 28.6 | 30.9 | 23.5 | 17.8 |
| MiniPilot (steervit data, distill, GCA 6–11) | 21.7 | 25.1 | 22.3 | 24.1 | 26.5 | 27.9 | 31.3 | 23.4 | 17.8 |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads) | 21.1 | 24.3 | 22.5 | 24.4 | 25.5 | 26.9 | 32.0 | 23.5 | 17.8 |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads, MLP connector) | 21.4 | 25.4 | 24.2 | 24.1 | 26.0 | 28.6 | 30.8 | 23.4 | 17.9 |
| MiniPilot (MLP connector + mask-sharpened teacher) | 21.1 | 24.2 | 23.4 | 24.4 | 25.0 | 24.8 | 30.7 | 23.4 | 17.8 |
| **MiniPilot** (+ presence loss) | 20.4 | 23.7 | 23.2 | 23.7 | 24.2 | 26.2 | 31.9 | 23.4 | 17.7 |
| NanoPilot | 22.5 | 24.9 | 22.8 | 24.6 | 27.4 | 26.1 | 30.3 | 23.3 | 17.3 |

### Model size and compute

| Model | Vision / Text | Total params | Trainable | FLOPs (B=1) | RefCOCO val PA |
|---|---|---:|---:|---:|---:|
| SteerViT (original) | DINOv2 ViT-B/14 / RoBERTa-large | 464.4M | 23.1M | 135.76G (336px) | 87.9 |
| MiniPilot (steervit data, distill) | DINOv3 ViT-S/16 / MiniLM-L6 | 53.3M (11.5%) | 9.03M | 11.55G (8.5%) | 82.9 |
| MiniPilot (steervit data, distill, GCA fix) | DINOv3 ViT-S/16 / MiniLM-L6 | 53.3M (11.5%) | 9.03M | 11.55G (8.5%) | 87.1 |
| MiniPilot (steervit data, distill, GCA 6–11) | DINOv3 ViT-S/16 / MiniLM-L6 | 48.9M (10.5%) | 4.59M | 10.69G (7.9%) | 87.7 |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads) | DINOv3 ViT-S/16 / MiniLM-L6 | 48.9M (10.5%) | 4.59M | 10.69G (7.9%) | 88.6 |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads, MLP connector) | DINOv3 ViT-S/16 / MiniLM-L6 | 49.9M (10.7%) | 5.62M | 10.74G (7.9%) | 88.4 |
| MiniPilot (MLP connector + mask-sharpened teacher) | DINOv3 ViT-S/16 / MiniLM-L6 | 49.9M (10.7%) | 5.62M | 10.74G (7.9%) | 90.5 |
| **MiniPilot** (+ presence loss) | DINOv3 ViT-S/16 / MiniLM-L6 | 49.9M (10.7%) | 5.62M | 10.74G (7.9%) | 91.3 |
| NanoPilot | ViT-Tiny/16 / MiniLM-L6 | 30.5M (6.6%) | 2.30M | 3.38G (2.5%) | 79.0 |

(%) is relative to SteerViT. Trainable = connector + GatedCrossAttn + lin_seg_head. Values are from the parameter / FLOPs tables printed by `test.py`.

## Findings, step by step

1. **bbox → SteerViT teacher** (distill vs steervit data): +1.5–4.7pt PA on RefCOCO / RefCOCO+ / RefCOCOg and mostly higher AHP (+1.4–3.9pt on RefCOCO+ / RefCOCOg); VG / GQA unchanged (−0.3 / +0.1pt PA). Val loss bottoms out at epoch 13; the epoch-26 checkpoint is 0.3–2pt lower in PA on most sets. At this point SteerViT was still 4.0–5.2pt better in PA on RefCOCO, 4.9pt on RefCOCOg, 3.8pt on VG and 9.1–12.2pt on RefCOCO+.
2. **GCA fix** (GCA fix vs distill) is the largest single gain: +3.0–5.6pt PA on RefCOCO / RefCOCO+ (+1.9pt on RefCOCOg, +4.3pt on VG, +4.9pt on GQA) and +3.2–9.8pt AHP.
3. **GCA only in blocks 6–11** (vs GCA fix) halves the GCA parameters (8.88M → 4.44M) and still improves PA by +1.4–2.4pt on RefCOCO+ and +1.9pt on RefCOCO testB (−0.1 to +0.6pt elsewhere) and AHP on every set (+0.1–1.3pt). The shallow GCAs had near-zero gates ([`analysis/gca`](../analysis/gca/README.md)).
4. **8 heads instead of 4** (same parameters and FLOPs) improves AHP on every set (+0.2–0.9pt) and PA on 7 of 9 sets (+0.9pt on RefCOCO val and RefCOCO+ testB; −0.1 / −0.3pt on RefCOCO testB / RefCOCO+ testA). The 4-head GCA relied on a single spatial-word head; with 8 heads the role is split over two heads and the importance is spread over more heads ([`analysis/gca_heads`](../analysis/gca_heads/README.md)). This model was the first to beat SteerViT on RefCOCO val PA (88.6 vs 87.9).
5. **MLP connector** (+1.03M parameters, +0.05G FLOPs) improves PA by +1.2–1.6pt on RefCOCO+ and RefCOCOg, +0.8pt on VG and +0.6pt on RefCOCO testB (−0.3 / −0.1 / −0.1pt on RefCOCO val / testA and GQA), and AHP by +1.1–1.9pt on RefCOCO+ and +0.8pt on RefCOCOg. By expression type ([`analysis/by_type_mlp`](../analysis/by_type_mlp)), the PA gap to SteerViT on long expressions (6+ words) shrinks from −7.6 to −3.6pt on RefCOCO+, from −3.2 to −1.8pt on RefCOCO and from −3.0 to −1.0pt on RefCOCOg. The mean PA over the 9 sets reached SteerViT's (79.2 vs 79.1), but AHP stayed 3.6–5.6pt lower on RefCOCO / RefCOCO+ / RefCOCOg; [`analysis/temperature`](../analysis/temperature/README.md) shows that this gap is mostly the sharpness of the heatmap.
6. **Mask-sharpened teacher** (MiniPilot vs MLP connector, same model, same cost) improves PA on RefCOCO / RefCOCO+ / RefCOCOg by +1.4–3.5pt and AHP by +6.4–9.1pt on RefCOCO, +3.4–4.6pt on RefCOCO+ and +2.9pt on RefCOCOg; VG and GQA, which have no masks, are unchanged. Unlike the bbox teacher, which lowered PA, it keeps the SteerViT heatmap inside the object and only removes the mass outside it. The largest gain is on RefCOCO expressions with spatial words (AHP 73.7 → 83.7; SteerViT 77.4, [`analysis/by_type_mask_full`](../analysis/by_type_mask_full)): SteerViT often spreads its heatmap over every instance of the same class ("left man" also lights up the other man), and the mask keeps only the referred one.
7. **Presence loss** (MiniPilot vs mask-sharpened teacher, same model, same cost; epochs take ~2h instead of ~1h40m) trains the overall height of the patch logits, which the softmax heatmap loss leaves free, to say whether the prompt is in the image. On the presence val pairs (COCO val2017) the AUROC of present vs absent names goes from 89.2 to 98.8, present names vs absent expressions from 82.3 to 99.6, and the accuracy of s > 0 from 71.3 to 95.4% (SteerViT: 89.9 / 83.3 / 74.4%); see [Presence](results.md#presence-is-the-object-in-the-image). The heatmaps are not hurt: PA is higher on 6 of 9 sets (+0.2–0.9pt; −0.2 / −0.6 / −0.2pt on RefCOCO testB, RefCOCO+ testB and RefCOCOg) and AHP on 8 (+0.2–0.6pt; RefCOCO+ testB unchanged). PA_wrong goes up on RefCOCO+ testB (+1.4pt) and RefCOCOg (+1.1pt), so ΔPA is 2.0 / 1.3pt lower there.

- **Backbone**: MiniPilot (DINOv3) beats NanoPilot (ViT-Tiny) even with the bbox teacher: +1.4–4.7pt PA on RefCOCO+ / RefCOCOg / VG and RefCOCO val / testA (−0.1pt on RefCOCO testB), and +2.0pt on GQA although GQA is in NanoPilot's training data (`--dataset all`) and not in MiniPilot's. NanoPilot's RefCOCO+ / RefCOCOg / GQA numbers are taken from the text logs (`result/ckpts_minilm_l6/logs/test_output_minilm_l6_*.txt`).

## Teacher pilots

5-epoch pilots on `--dataset steervit` with VG capped at 500k samples/epoch (`--vg-per-epoch 500000`, ~1.06M samples/epoch).

**bbox vs SteerViT vs both** (MiniPilot with the original GCA): `steervit` gave the best PA on almost every set (+1.3–4.3pt over `bbox`); `both` (0.5 × SteerViT + 0.5 × bbox) was close in PA and had the best AHP on RefCOCO. The full `steervit` run is step 1 above.

**Mask-sharpened teacher** (MLP-connector model, `result/run_pilot_mask.sh`):

| | RefCOCO val | testA | testB | RefCOCO+ val | testA | testB | RefCOCOg val | VG val | GQA val |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PA, SteerViT teacher | 86.8 | 89.3 | 83.1 | 75.0 | 82.1 | 67.0 | 78.5 | 68.6 | 56.3 |
| PA, mask-sharpened | **88.9** | **90.6** | **85.9** | **75.7** | **82.3** | **68.7** | **80.1** | **68.7** | **56.4** |
| AHP, SteerViT teacher | 74.1 | 78.4 | 69.5 | 66.6 | 73.4 | 58.4 | 70.0 | **58.0** | 48.1 |
| AHP, mask-sharpened | **82.0** | **85.2** | **78.9** | **69.5** | **75.9** | **61.3** | **73.0** | 57.7 | **49.4** |

PA is higher on all 9 sets (+0.1–2.8pt) and AHP by +6.8–9.4pt on RefCOCO and +2.5–2.9pt on RefCOCO+ / RefCOCOg. By expression type ([`analysis/by_type_mask`](../analysis/by_type_mask)), the RefCOCO AHP gain is +10.8pt on expressions with spatial words and +2.8pt without, the same as RefCOCO+ (+2.8pt); RefCOCO gains more because two thirds of its expressions have spatial words. The full run is step 6.

## Training options that did not help

On `--dataset steervit` with the bbox teacher, none of these beat the plain recipe (PA within ±2pt, AHP mostly lower):

| Option | Effect |
|---|---|
| `--vg-per-epoch N` | use a random subset of N VG samples per epoch (tried with 1M; presets with VG only) |
| `--augment` | bbox-preserving random crop (scale 0.6–1) + brightness/contrast jitter; no flip (texts contain left/right). Not compatible with `--teacher-cache` |
| `--warmup-epochs E` | linear warmup for E epochs, then per-step cosine (tried with 1, together with `--augment`) |

The bbox-teacher run stops improving in val loss after ~epoch 10–12.

### Presence score over the top-k patches (`--presence-topk 4`)

With the presence loss, the logits of an image that contains the object are raised as a whole, background included (median patch logit on 500 COCO val targets: −0.93 without the presence loss, +1.93 with it). The soft CE keeps the object–background gap fixed, and with s = log mean exp over all patches a small object needs logits about log(1 / area) higher to make s large, so the background is lifted too. `--presence-topk 4` takes s over the 4 highest patches instead (same recipe otherwise, 15 epochs, best at 15):

| Presence score | Background median | Background patches with z > 0 | PA | AHP | Presence AUROC (name) | Presence accuracy |
|---|---:|---:|---:|---:|---:|---:|
| none (no presence loss) | −0.93 | 24% | 85.4 | 76.8 | 89.2 | 71.3 |
| all patches (**MiniPilot**) | +1.93 | 69% | 86.4 | 76.2 | 98.8 | 95.4 |
| top-4 patches | +0.02 | 42% | 87.0 | 75.6 | 98.7 | 95.5 |

PA / AHP and the background statistics are for the category name on 500 COCO val targets of the VP cache; the presence columns are from `tools/eval_presence.py`. Top-4 halves the lift and pushes absent prompts lower (mean max logit −4.2 vs −2.2), but the heatmaps on the object are weaker (lower peak logits, AHP −0.6pt) and the lift is still visible in cluttered scenes. Similar objects (another monitor for "tv", a car next to an airplane) get some heat in all three models: the SteerViT teacher puts even more mass there (45% on the car in that example). MiniPilot keeps the all-patch score; figures subtract the per-image median instead (`tools/vis_teaser.py --scale presence`).

## Analyses

| Folder | Question | Main result |
|---|---|---|
| [`analysis/gca`](../analysis/gca/README.md) | What does each GCA layer do? | Shallow GCAs (blocks 0–5) had near-zero gates → step 3 |
| [`analysis/gca_heads`](../analysis/gca_heads/README.md) | What does each GCA head do? (zero ablation) | The 4-head GCA had one spatial-word head; with 8 heads the role is split over two → step 4 |
| [`analysis/gca_heads_mean`](../analysis/gca_heads_mean) | Is the uniform PA drop under head ablation a side effect of zeroing? (mean ablation) | The offset explains only ~20% of it; PA is fragile to any head removal |
| [`analysis/by_type`](../analysis/by_type/README.md) | Which expressions does the 8-head model lose to SteerViT? | Long expressions (6+ words), especially on RefCOCO+ (−7.6pt PA); spatial and color words are not weak |
| [`analysis/by_type_mlp`](../analysis/by_type_mlp) | Does the MLP connector close that gap? | Long-expression gap −7.6 → −3.6pt on RefCOCO+ |
| [`analysis/by_type_mask`](../analysis/by_type_mask) / [`by_type_mask_full`](../analysis/by_type_mask_full) | Where does the mask-sharpened teacher help? | Spatial-word expressions on RefCOCO (AHP +10pt) |
| [`analysis/gqa`](../analysis/gqa/README.md) | Why is GQA val the lowest set? | Texts are only "attribute name"; 25% of samples have the same text for several objects in the image, and 53% of objects cover < 5% of the image |
| [`analysis/temperature`](../analysis/temperature/README.md) | Is the AHP gap to SteerViT a sharpness gap? | Yes: at softmax temperature 0.7 the 8-head model matches SteerViT's AHP on RefCOCO / RefCOCOg (PA is unchanged by temperature) → step 6 |

`tools/eval_by_type.py` fixes one expression per sample, so its overall numbers differ slightly from the tables above.

## Reproducing the intermediate models

The distill model (step 1) was trained with `train.sh` and the teacher cache:

```bash
CUDA_VISIBLE_DEVICES=0 IMG_CACHE=/data2/kato/dataset/img_cache_224 TAG=distill \
EXTRA="--teacher steervit --teacher-cache /data2/kato/dataset/teacher_cache_steervit --max-val 30000" \
    bash train.sh minipilot steervit
```

With the cache an epoch takes ~85 min (the same as the bbox teacher); with the live teacher it would be ~4.5h. Steps 2–6 use the MiniPilot command in the [training page](training.md#training-minipilot) and drop the flags added after them (`--mask-cache`, `--connector mlp`, `--gca-heads 8`, `--gca-blocks 6-11`). Val loss is not comparable across teachers (bbox / SteerViT / mask-sharpened); compare runs with `test.sh`.
