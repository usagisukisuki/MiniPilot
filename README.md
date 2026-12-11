<p align="center">
  <img src="assets/minipilot_logo.svg" alt="MiniPilot logo" width="600">
</p>

---
<p align="center">
  <img src="assets/model_size_comparison.png" alt="Model size comparison" width="800">
</p>


## Model

| Name | Vision Encoder | Text Encoder | Grid | `d_vis` | Params (trainable) |
|------|---------------|-------------|---------|---------|----------------------|
| **MiniPilot** | DINOv3 ViT-S/16 (`dinov3_vits`) | MiniLM-L6 (`minilm-l6`) | 14×14 (196) | 384 | ~5.6M |
| **NanoPilot** | ViT-Tiny/16 (`vit_tiny`) | MiniLM-L6 (`minilm-l6`) | 14×14 (196) | 192 | ~2M |
| **PicoPilot** | EfficientFormerV2-S0 (`efficientformerv2_s0`) | MiniLM-L6 (`minilm-l6`) | 7×7 (49) | 176 | ~1.1M |
| **FemtoPilot** | MobileViT-XXS (`mobilevit_xxs`) | MiniLM-L6 (`minilm-l6`) | 8×8 (64) | 320 | ~2M |

```bash
# MiniPilot (GCA in blocks 6–11 with 8 heads, MLP connector, SteerViT teacher sharpened by the object mask;
# needs the teacher cache and the mask cache, see "Teacher cache" and "Mask-sharpened teacher" below)
python train.py --config configs/config.yaml --vision-encoder dinov3_vits --text-encoder minilm-l6 \
    --dataset steervit --teacher steervit --epochs 15 --batch-size 256 --grad-accum 2 \
    --img-cache /data2/kato/dataset/img_cache_224 \
    --teacher-cache /data2/kato/dataset/teacher_cache_steervit \
    --mask-cache /data2/kato/dataset/mask_cache_steervit --mask-eps 0.1 \
    --steervit-ckpt ./pretrained_weights/steervit_dinov2_base.pth \
    --gca-mask --gca-pos pre --gca-blocks 6-11 --gca-heads 8 --connector mlp \
    --out ./result/ckpts_minipilot

# NanoPilot
python train.py --config configs/config.yaml --vision-encoder vit_tiny --text-encoder minilm-l6 --out ./result/ckpts_nanopilot

# PicoPilot
python train.py --config configs/config.yaml --vision-encoder efficientformerv2_s0 --text-encoder minilm-l6 --out ./result/ckpts_picopilot

# FemtoPilot
python train.py --config configs/config.yaml --vision-encoder mobilevit_xxs --text-encoder minilm-l6 --out ./result/ckpts_femtopilot
```

## Result

Results of the CORE benchmark proxy evaluation (`test.py`). Values are in %; bold marks the best value in each column among the small models (excluding SteerViT).
MiniPilot (steervit data) is trained with `--teacher bbox --dataset steervit --epochs 30` (RefCOCO/+/g, VG, LVIS, Mapillary; no GQA) and is evaluated at its best-val-loss epoch (12). MiniPilot (steervit data, distill) is the same except that the teacher is the SteerViT heatmap instead of the bbox (`--teacher steervit`, precomputed with `tools/precompute_teacher.py` and loaded with `--teacher-cache`; val with `--max-val 30000`); it was stopped during epoch 27 and is evaluated at its best-val-loss epoch (13). MiniPilot (steervit data, distill, GCA fix) uses the same teacher cache with two changes to the GCA: it runs before each block's self-attention as in SteerViT (`--gca-pos pre`), and it ignores text padding tokens (`--gca-mask`). MiniPilot (steervit data, distill, GCA 6–11) is GCA fix with GCA only in blocks 6–11 (`--gca-blocks 6-11`, half the GCA parameters). MiniPilot (steervit data, distill, GCA 6–11, 8 heads) is GCA 6–11 with 8 heads of 48 dims instead of 4 heads of 96 dims in each GCA (`--gca-heads 8`, same parameters). MiniPilot (steervit data, distill, GCA 6–11, 8 heads, MLP connector) is 8 heads with a 2-layer MLP connector (Linear 384→1536 → GELU → Linear 1536→384, `--connector mlp`, +1.03M parameters) instead of a single Linear. **MiniPilot** (the current model) is MLP connector trained with the SteerViT heatmap sharpened by the object's segmentation mask: q' ∝ q_SteerViT · (mask coverage of each patch + 0.1) (`--mask-cache`, see [Mask-sharpened teacher](#mask-sharpened-teacher---mask-cache)); VG has no masks and keeps q_SteerViT. All five are trained for 15 epochs and evaluated at their best-val-loss epoch (15, 15, 14, 11 and 11). NanoPilot is trained with `--teacher bbox --dataset all --epochs 30` (RefCOCO/+/g, VG, GQA). SteerViT is the original pretrained model (`steervit_dinov2_base.pth`, 336px input, 24×24 grid) evaluated with the same script.

- **PA** (Pointing Accuracy): fraction of samples where the center of the heatmap's argmax patch falls inside the GT bbox (↑)
- **AHP** (Avg Heatmap Precision): fraction of heatmap mass inside the GT bbox (↑)
- **PA_wrong**: PA when the text prompts are shuffled. The larger the gap to PA, the more the model relies on the text to localize

### PA (%)

| Model | RefCOCO val | RefCOCO testA | RefCOCO testB | RefCOCO+ val | RefCOCO+ testA | RefCOCO+ testB | RefCOCOg val | VG val | GQA val |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SteerViT (original) | 87.9 | 89.6 | 85.3 | 80.4 | 86.3 | 74.3 | 84.2 | 71.1 | 53.0 |
| MiniPilot (steervit data) | 81.3 | 82.8 | 77.5 | 66.6 | 74.1 | 59.9 | 75.2 | 67.7 | 53.7 |
| MiniPilot (steervit data, distill) | 82.9 | 85.6 | 80.1 | 71.3 | 76.5 | 62.1 | 79.3 | 67.3 | 53.8 |
| MiniPilot (steervit data, distill, GCA fix) | 87.1 | 90.0 | 83.1 | 75.1 | 82.1 | 66.3 | 81.2 | 71.6 | 58.7 |
| MiniPilot (steervit data, distill, GCA 6–11) | 87.7 | 90.0 | 85.0 | 76.7 | 83.5 | 68.7 | 81.0 | 71.9 | 58.7 |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads) | 88.6 | 90.4 | 85.0 | 77.0 | 83.2 | 69.6 | 81.2 | 72.2 | **58.8** |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads, MLP connector) | 88.4 | 90.3 | 85.6 | 78.6 | 84.7 | 70.8 | 82.6 | **73.0** | 58.7 |
| **MiniPilot** (MLP connector + mask-sharpened teacher) | **90.5** | **92.1** | **89.0** | **80.3** | **86.1** | **74.2** | **85.2** | 72.9 | 58.7 |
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
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads, MLP connector) | 76.3 | 80.3 | 71.8 | 70.0 | 76.6 | 62.0 | 73.8 | **61.3** | 50.2 |
| **MiniPilot** (MLP connector + mask-sharpened teacher) | **83.9** | **86.8** | **80.9** | **73.7** | **80.0** | **66.5** | **76.7** | **61.3** | **51.2** |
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
| **MiniPilot** (MLP connector + mask-sharpened teacher) | 21.1 | 24.2 | 23.4 | 24.4 | 25.0 | 24.8 | 30.7 | 23.4 | 17.8 |
| NanoPilot | 22.5 | 24.9 | 22.8 | 24.6 | 27.4 | 26.1 | 30.3 | 23.3 | 17.3 |

- Fixing the GCA (GCA fix vs distill) is the largest single gain: +3.0–5.6pt PA on RefCOCO / RefCOCO+ (+1.9pt on RefCOCOg, +4.3pt on VG, +4.9pt on GQA) and +3.2–9.8pt AHP.
- Keeping GCA only in blocks 6–11 (GCA 6–11 vs GCA fix) halves the GCA parameters (8.88M → 4.44M) and still improves PA by +1.4–2.4pt on RefCOCO+ and +1.9pt on RefCOCO testB (−0.1 to +0.6pt elsewhere, −0.1pt on RefCOCOg) and AHP on every set (+0.1–1.3pt). The shallow GCAs had near-zero gates (layer-wise analysis in `analysis/gca/README.md`).
- Splitting each GCA into 8 heads instead of 4 (8 heads vs GCA 6–11, same parameters and FLOPs) improves AHP on every set (+0.2–0.9pt) and PA on 7 of 9 sets (+0.9pt on RefCOCO val and RefCOCO+ testB; −0.1 / −0.3pt on RefCOCO testB / RefCOCO+ testA). In the per-head analysis (`analysis/gca_heads/README.md`), the 4-head GCA relied on a single spatial-word head; with 8 heads, the role is split over two heads and the importance is spread over more heads.
- Replacing the Linear connector with a 2-layer MLP (MLP connector vs 8 heads, +1.03M parameters, +0.05G FLOPs) improves PA by +1.2–1.6pt on RefCOCO+ and RefCOCOg, +0.8pt on VG and +0.6pt on RefCOCO testB (−0.3 / −0.1 / −0.1pt on RefCOCO val / testA and GQA), and AHP by +1.1–1.9pt on RefCOCO+ and +0.8pt on RefCOCOg (−0.3pt on GQA). By expression type (`tools/eval_by_type.py`, results in `analysis/by_type_mlp/`), the PA gap to SteerViT on long expressions (6+ words) shrinks from −7.6 to −3.6pt on RefCOCO+, from −3.2 to −1.8pt on RefCOCO and from −3.0 to −1.0pt on RefCOCOg, and on RefCOCO+ expressions with spatial words from −5.4 to −1.3pt.
- With the MLP connector, the mean PA over the 9 sets reached SteerViT's (79.2 vs 79.1), but AHP stayed 3.6–5.6pt lower on RefCOCO / RefCOCO+ / RefCOCOg (mean 69.2 vs 72.3); `analysis/temperature/README.md` shows that this gap is mostly the sharpness of the heatmap.
- Sharpening the teacher with the object mask (MiniPilot vs MLP connector, same model, same cost) improves PA on RefCOCO / RefCOCO+ / RefCOCOg by +1.4–3.5pt and AHP by +6.4–9.1pt on RefCOCO, +3.4–4.6pt on RefCOCO+ and +2.9pt on RefCOCOg; VG and GQA, which have no masks, are unchanged (PA −0.0 / −0.1pt). Unlike the bbox teacher, which lowered PA, it keeps the SteerViT heatmap inside the object and only removes the mass outside it. By expression type (`analysis/by_type_mask_full/`), the largest gain is on RefCOCO expressions with spatial words (AHP +10.0pt, from 73.7 to 83.7; SteerViT 77.4): SteerViT often spreads its heatmap over every instance of the same class ("left man" also lights up the other man), and the mask keeps only the referred one. A 5-epoch pilot (VG capped at 500k samples/epoch, `analysis/by_type_mask/`) showed the same pattern, with PA higher on all 9 sets than the same pilot without the mask.
- Compared with SteerViT, **MiniPilot** is higher in PA on RefCOCO val / testA / testB (+2.6 / +2.5 / +3.7pt), RefCOCOg (+1.0pt), VG (+1.8pt) and GQA (+5.7pt), on par on RefCOCO+ (−0.1 / −0.2 / −0.1pt), and higher in the mean over the 9 sets (PA 81.0 vs 79.1, AHP 73.4 vs 72.3). AHP is higher on RefCOCO (+2.6–5.5pt) and GQA (+3.3pt), equal on RefCOCO+ testB and 1.2–2.2pt lower on RefCOCO+ val / testA and RefCOCOg. The remaining gap is in long RefCOCO+ expressions (PA −1.7pt, AHP −2.7pt by expression type), which describe the object by appearance only. PA_wrong is lower than SteerViT's on every set.
- SteerViT is better on RefCOCO / RefCOCO+ / RefCOCOg and VG. The PA gap to MiniPilot (steervit data, distill) is 4.0–5.2pt on RefCOCO, 4.9pt on RefCOCOg, 3.8pt on VG and largest on RefCOCO+ (9.1–12.2pt). On GQA, which neither model was trained on, MiniPilot is slightly higher (53.8 vs 53.0).
- Distilling from SteerViT improves MiniPilot (steervit data) by +1.5–4.7pt PA on RefCOCO / RefCOCO+ / RefCOCOg and mostly raises AHP (+1.4–3.9pt on RefCOCO+ / RefCOCOg), with VG / GQA unchanged (−0.3 / +0.1pt PA). In a 5-epoch pilot (VG 500k/epoch), the SteerViT teacher beat the bbox teacher by +1.3–4.3pt PA on every set and was on par with averaging the two (`--teacher both`). Val loss bottoms out at epoch 13; the epoch-26 checkpoint is 0.3–2pt lower in PA on most sets.
- MiniPilot (steervit data) with the bbox teacher stops improving in val loss after ~epoch 10–12. Capping VG at 1M samples/epoch (`--vg-per-epoch`) and augmentation + 1-epoch warmup (`--augment --warmup-epochs 1`) did not improve it (PA within ±2pt, AHP mostly lower).
- MiniPilot (DINOv3) beats NanoPilot (ViT-Tiny) even with the bbox teacher: +1.4–4.7pt PA on RefCOCO+ / RefCOCOg / VG and RefCOCO val / testA (−0.1pt on RefCOCO testB), and +2.0pt on GQA although GQA is in NanoPilot's training data (`--dataset all`) and not in MiniPilot's.
- NanoPilot's RefCOCO+ / RefCOCOg / GQA numbers are taken from the text logs (`result/ckpts_minilm_l6/logs/test_output_minilm_l6_*.txt`).

### Model size and compute (vs. SteerViT)

| Model | Vision / Text | Total params | Trainable | FLOPs (B=1) | RefCOCO val PA |
|---|---|---:|---:|---:|---:|
| SteerViT (original) | DINOv2 ViT-B/14 / RoBERTa-large | 464.4M | 23.1M | 135.76G (336px) | 87.9 |
| MiniPilot (steervit data, distill) | DINOv3 ViT-S/16 / MiniLM-L6 | 53.3M (11.5%) | 9.03M | 11.55G (8.5%) | 82.9 |
| MiniPilot (steervit data, distill, GCA fix) | DINOv3 ViT-S/16 / MiniLM-L6 | 53.3M (11.5%) | 9.03M | 11.55G (8.5%) | 87.1 |
| MiniPilot (steervit data, distill, GCA 6–11) | DINOv3 ViT-S/16 / MiniLM-L6 | 48.9M (10.5%) | 4.59M | 10.69G (7.9%) | 87.7 |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads) | DINOv3 ViT-S/16 / MiniLM-L6 | 48.9M (10.5%) | 4.59M | 10.69G (7.9%) | 88.6 |
| MiniPilot (steervit data, distill, GCA 6–11, 8 heads, MLP connector) | DINOv3 ViT-S/16 / MiniLM-L6 | 49.9M (10.7%) | 5.62M | 10.74G (7.9%) | 88.4 |
| **MiniPilot** (MLP connector + mask-sharpened teacher) | DINOv3 ViT-S/16 / MiniLM-L6 | 49.9M (10.7%) | 5.62M | 10.74G (7.9%) | 90.5 |
| NanoPilot | ViT-Tiny/16 / MiniLM-L6 | 30.5M (6.6%) | 2.30M | 3.38G (2.5%) | 79.0 |

- (%) is relative to SteerViT. Trainable = connector + GatedCrossAttn + lin_seg_head.
- Values are taken from the parameter / FLOPs tables printed by `test.py`.
- 76% of SteerViT's parameters are in the text encoder (RoBERTa-large, 355M). For MiniPilot / NanoPilot the text side (MiniLM-L6, 22.7M) still accounts for 40–70% of the total.
- SteerViT was evaluated with `test.py` (without `--no-steervit`); logs are in `result/steervit_original/logs/test_output_steervit_*.txt`. MiniPilot (steervit data, distill) reaches 94% of SteerViT's RefCOCO val PA with 11.5% of the parameters and 8.5% of the FLOPs. MiniPilot (steervit data, distill, GCA 6–11, 8 heads) exceeds it (88.6 vs 87.9) with 10.5% of the parameters and 7.9% of the FLOPs. With the MLP connector (49.9M, 10.7% of the parameters; 10.74G, 7.9% of the FLOPs), the RefCOCO val PA is 88.4 and the mean PA over the 9 sets matches SteerViT's (79.2 vs 79.1). **MiniPilot** has the same size and reaches 90.5 RefCOCO val PA (+2.6pt over SteerViT) and a higher mean PA and AHP than SteerViT with 10.7% of the parameters and 7.9% of the FLOPs.

---

## Architecture

```
Text input
  └─ Text encoder (frozen, selected with --text-encoder)
       └─ connector: Linear(d_text → d_vis), or MLP with --connector mlp  ★trained
            └─ GatedCrossAttn × n_blocks  ★trained
                 └─ Vision backbone (pretrained, frozen, selected with --vision-encoder)
                      └─ lin_seg_head: Linear(d_vis → 1)  ★trained
                           └─ patch logits (grid×grid patches)

Loss: SoftCE(student_logits, teacher_soft)
```

| Component | Params | Trained |
|--------------|------------|------|
| Vision backbone | see table below | ✗ frozen (ImageNet pretrained) |
| Text encoder | see table below | ✗ frozen |
| connector (d_text→d_vis) | d_text × d_vis | ✓ |
| GatedCrossAttn × n | ~1–3M | ✓ |
| lin_seg_head | d_vis + 1 | ✓ |

---

## Vision encoder (`--vision-encoder`)

The backbone can be switched with `--vision-encoder`.

| Key | Model | Input resolution | Grid | `d_vis` | GCA insertion points |
|------|--------|-----------|---------|---------|-------------|
| `vit_tiny` (default) | `vit_tiny_patch16_224` | 224×224 | 14×14 (196) | 192 | after every Transformer block (×12) |
| `dinov3_vits` | `vit_small_patch16_dinov3.lvd1689m` | 224×224 | 14×14 (196) | 384 | after every Transformer block (×12) |
| `efficientformerv2_s0` | `efficientformerv2_s0.snap_dist_in1k` | 224×224 | 7×7 (49) | 176 | after every block (×14: s0×2, s1×2, s2×6, s3×4) |
| `fastvit_t8` | `fastvit_t8.apple_dist_in1k` | 256×256 | 8×8 (64) | 768 | after every stage (×4) |
| `mobilevit_xxs` | `mobilevit_xxs` | 256×256 | 8×8 (64) | 320 | after every stage (×5) |

- `vit_tiny` / `dinov3_vits`: patch-token ViTs with a CLS token (num_prefix=1)
- `efficientformerv2_s0`: hierarchical ViT (stem + 4 stages). Early stages are MLP-only, later stages use Attention2d. No CLS token (num_prefix=0)
- `fastvit_t8` / `mobilevit_xxs`: CNN-like stem + stages + final_conv structure. No CLS token (num_prefix=0)

Changing the vision encoder automatically changes the `connector` size (`d_text → d_vis`) and the number of GCA blocks.  
The setting is saved in the checkpoint and restored automatically when `test.py` loads it.

```bash
python train.py --config configs/config.yaml --vision-encoder efficientformerv2_s0 --out ./result/ckpts_picopilot
python train.py --config configs/config.yaml --vision-encoder fastvit_t8 --out ./result/ckpts_fastvit
python train.py --config configs/config.yaml --vision-encoder mobilevit_xxs --out ./result/ckpts_mobilevit
```

---

## Text encoder (`--text-encoder`)

| Key | Model | `d_text` | Params |
|------|--------|----------|------------|
| `distilroberta` (default) | `distilbert/distilroberta-base` | 768 | ~82M |
| `tinybert-l6` | `huawei-noah/TinyBERT_General_6L_768D` | 768 | ~67M |
| `tinybert-l4` | `huawei-noah/TinyBERT_General_4L_312D` | 312 | ~14M |
| `minilm-l6` | `sentence-transformers/all-MiniLM-L6-v2` | 384 | ~23M |

Changing the text encoder automatically changes the `connector` size (`d_text → d_vis`) as well.  
The text encoder is saved in the checkpoint and restored automatically when `test.py` loads it.

---

## Teacher types (`--teacher`)

The `--teacher` option selects the soft target the student is trained to match (soft cross-entropy on the patch logits).

| `--teacher` | Teacher distribution | Needs SteerViT | Used for |
|---|---|---|---|
| `steervit` (default) | SteerViT heatmap (optionally sharpened by the object mask, `--mask-cache`) | yes (or a teacher cache) | MiniPilot (with `--mask-cache`), MiniPilot (steervit data, distill) |
| `bbox` | patch-overlap area of the GT bbox | no | MiniPilot (steervit data), NanoPilot |
| `both` | 0.5 × SteerViT + 0.5 × bbox | yes (or a teacher cache) | — |

### `steervit`

```
full_img (224px, the same image the student sees)
  → bicubic resize → 336px
  → SteerViT (DINOv2-base + RoBERTa-large, frozen)
  → patch logits (24×24 = 576) → softmax
  → bilinear resize → student grid (e.g. 14×14) → renormalize → teacher_soft
```

- Pros: soft targets that reflect what the text refers to, from a model that already learned text–image correspondence
- Cons: the teacher forward is expensive (~3× slower training for MiniPilot); use a [teacher cache](#teacher-cache-toolsprecompute_teacherpy) for full-scale runs

### `bbox`

```
bbox [x1, y1, x2, y2] (relative coordinates)
  → intersection area with each student patch
  → normalize → teacher_soft
```

- Pros: no SteerViT needed, fast, faithful to the annotations
- Cons: treats the bbox interior uniformly, so the meaning of the text is not reflected

### `both`

```
teacher_soft = 0.5 × steervit_soft + 0.5 × bbox_soft
```

### Mask-sharpened teacher (`--mask-cache`)

Used for **MiniPilot**. With `--teacher steervit --teacher-cache`, `--mask-cache` multiplies the SteerViT heatmap by the object's segmentation mask before the loss:

```
cov[p]       = fraction of student patch p covered by the object mask (0–1)
teacher_soft = normalize(steervit_soft × (cov + eps))     # eps = --mask-eps, default 0.1
```

- Masks: RefCOCO / RefCOCO+ / RefCOCOg use the COCO polygons in `instances.json`; LVIS / Mapillary use `mask_rle` from the DAM annotations. VG has no masks, so its rows keep `steervit_soft` (757,010 of 5,067,358 rows have a mask).
- It keeps the ranking inside the object and the soft structure of the SteerViT heatmap, and removes most of the mass on other objects (e.g. the other instances of the same class that SteerViT also highlights for "left man").
- Val loss is still computed against the unsharpened SteerViT heatmap, so it is ~0.006 higher than without the mask; compare runs with `test.sh`.

Make the cache once (CPU only, ~55 min with 16 processes, 240MB):

```bash
python tools/precompute_mask.py --dataset steervit --out /data2/kato/dataset/mask_cache_steervit \
    --teacher-cache /data2/kato/dataset/teacher_cache_steervit   # checks that the rows match
```

It writes `mask.dat` ((M, 196) float16 coverage), `mask_idx.npy` (teacher-cache row → mask row, −1 for no mask) and `meta.json`.

### Which teacher to use

In a 5-epoch pilot on `--dataset steervit` (VG capped at 500k samples/epoch, MiniPilot), `steervit` gave the best PA on almost every set (+1.3–4.3pt over `bbox`); `both` was close in PA and had the best AHP on RefCOCO. The full run with `steervit` is the "MiniPilot (steervit data, distill)" row in [Result](#result). In a second 5-epoch pilot with the MLP-connector model, adding `--mask-cache` raised PA on all 9 sets (+0.1–2.8pt) and AHP by +6.8–9.4pt on RefCOCO and +2.5–2.9pt on RefCOCO+ / RefCOCOg; this is the recipe of **MiniPilot**.

---

## Environment

```bash
conda activate tinysteer
pip install -r requirements.txt
```

Required packages: `torch`, `torchvision`, `timm >= 1.0`, `transformers`, `pycocotools`, `tqdm`, `matplotlib`, `numpy`, `Pillow`, `pyyaml`, and `steervit` (installed from GitHub by `requirements.txt`; needed for `--teacher steervit/both` and for the SteerViT comparison in `test.py`).

---

## Datasets

| Dataset | `--dataset` | Path | Notes |
|-------------|---|------|------|
| RefCOCO / RefCOCO+ / RefCOCOg | `refcoco` / `refcoco+` / `refcocog` | `/data2/kato/dataset/coco/{refcoco,refcoco+,refcocog}/` | `refs(unc).p` / `refs(umd).p` + `instances.json`; one referring expression is sampled at random per epoch |
| COCO 2017 | `coco` | `/data2/kato/dataset/coco/` | `train2017/`, `val2017/`, `annotations/` |
| Visual Genome | `vg` | `/data2/kato/dataset/vg/` | `region_descriptions.json`; no official split, last 5% of images (by ID) is val |
| GQA | `gqa` | `/data2/kato/dataset/GQA/` | `*_sceneGraphs.json` |
| LVIS (DAM captions) | `lvis` | `/data2/kato/dataset/dam/` + COCO images | Describe Anything localized captions; bbox from the mask |
| Mapillary (DAM captions) | `mapillary` | `/data2/kato/dataset/dam/` + `/data2/kato/dataset/mapillary/` | same as above |

Presets that concatenate several datasets:

| `--dataset` | Contents | Train samples |
|---|---|---:|
| `all` | RefCOCO, RefCOCO+, RefCOCOg, VG, GQA | — |
| `steervit` | RefCOCO, RefCOCO+, RefCOCOg, VG, LVIS, Mapillary (SteerViT's training data; no GQA) | 4.87M (VG 4.31M) |

Paths can be changed in the `paths` section of `config.yaml` or with `--coco-root` / `--vg-root` / `--gqa-root` / `--dam-root` / `--mapillary-root`.

### Image cache (`tools/build_img_cache.py`)

Random reads of the original images from an HDD make the DataLoader I/O-bound. `tools/build_img_cache.py` resizes every train/val image to the student input size once (JPEG q=98, 4:4:4; the same aspect-ignoring resize the dataset does), and `--img-cache` (or `IMG_CACHE=` for `train.sh`) reads from it.

```bash
python tools/build_img_cache.py --dataset steervit --size 224 --out /data2/kato/dataset/img_cache_224
```

---

## Config file (`config.yaml`)

All parameters and paths can be managed in `config.yaml`.  
**Priority: CLI arguments > config.yaml > argparse defaults**

```yaml
paths:
  coco_root:     "/data2/kato/dataset/coco"
  vg_root:       "/data2/kato/dataset/vg"
  gqa_root:      "/data2/kato/dataset/GQA"
  steervit_ckpt: "/path/to/steervit_dinov2_base.pth"

train:
  text_encoder: "distilroberta"   # distilroberta | tinybert-l6 | tinybert-l4 | minilm-l6
  teacher:      "steervit"        # steervit | bbox | both
  dataset:      "refcoco"
  epochs:       50
  batch_size:   64
  lr:           3.0e-4
  out:          "./result/ckpts"
  ...

test:
  ckpt:       null   # default for test.py --ckpt
  dataset:    "refcoco"
  batch_size: 64
  ...
```

```bash
# Run with config.yaml as the base (CLI arguments override)
python train.py --config configs/config.yaml

# Override only part of the config
python train.py --config configs/config.yaml --epochs 30 --batch-size 128 --text-encoder tinybert-l4
```

---

## Training

### `train.sh` (recommended)

```bash
# bash train.sh <minipilot|nanopilot|picopilot|femtopilot> [dataset=all]
CUDA_VISIBLE_DEVICES=0 IMG_CACHE=/data2/kato/dataset/img_cache_224 bash train.sh minipilot steervit
```

`train.sh` fixes `--text-encoder minilm-l6 --teacher bbox --epochs 15 --num-workers 4` and a per-model batch size (MiniPilot: 256 × grad-accum 2). The results in [Result](#result) were trained with `--epochs 30`; best val loss was at epoch 12–13, so the default is now 15 (the cosine schedule is per run, so a 15-epoch run decays the lr twice as fast). The output goes to `./result/ckpts_<model>` (`all`) or `./result/ckpts_<model>_<dataset>`. Environment variables:

| Variable | Effect |
|---|---|
| `IMG_CACHE=<dir>` | read images from the [image cache](#image-cache-toolsbuild_img_cachepy) |
| `TAG=<name>` | append `_<name>` to the output directory |
| `EXTRA="<args>"` | extra `train.py` arguments; they come last, so they override the fixed ones (e.g. `--teacher`) |
| `RESUME=<ckpt>` | resume from `<out>/last.pth` (the log is appended) |

### `train.py`

```bash
# Run with the default settings in config.yaml
python train.py --config configs/config.yaml

# Different text / vision encoder
python train.py --config configs/config.yaml --text-encoder minilm-l6 --out ./result/ckpts_minilm_l6
python train.py --config configs/config.yaml --vision-encoder dinov3_vits --out ./result/ckpts_dinov3_vits

# bbox teacher (no SteerViT needed, fast)
python train.py --config configs/config.yaml --teacher bbox

# All datasets
python train.py --config configs/config.yaml --dataset all --batch-size 512 --teacher bbox
```

Default settings (`train.py` without `--config`):

| Setting | Value |
|------|---|
| backbone | `vit_tiny` (ImageNet pretrained, frozen) |
| text encoder | `distilroberta` (frozen) |
| teacher | `steervit` |
| full image size (student) | 224×224 (256×256 for `fastvit_t8` / `mobilevit_xxs`) |
| full image size (teacher) | 336×336 (bicubic resize internally) |
| epochs / batch size | 50 / 64 |
| lr | 3e-4, cosine per epoch → 3e-6 (`--warmup-epochs > 0`: linear warmup + per-step cosine) |
| optimizer | AdamW (weight_decay=1e-2), bf16 AMP |
| best checkpoint | lowest total val loss |

### Distillation from SteerViT (MiniPilot, steervit data)

The "MiniPilot (steervit data, distill)" result was trained in two steps:

```bash
# 1. Precompute the SteerViT heatmaps for all train samples (~2.5h on one 24GB GPU, 5.8GB)
CUDA_VISIBLE_DEVICES=0 python tools/precompute_teacher.py --dataset steervit \
    --img-cache /data2/kato/dataset/img_cache_224 \
    --steervit-ckpt ./pretrained_weights/steervit_dinov2_base.pth \
    --out /data2/kato/dataset/teacher_cache_steervit

# 2. Train with the cache (same recipe as the bbox baseline, only the teacher changes)
CUDA_VISIBLE_DEVICES=0 IMG_CACHE=/data2/kato/dataset/img_cache_224 TAG=distill \
EXTRA="--teacher steervit --teacher-cache /data2/kato/dataset/teacher_cache_steervit --max-val 30000" \
    bash train.sh minipilot steervit
```

With the cache an epoch takes ~85 min (the same as the bbox teacher); with the live teacher it would be ~4.5h. Val loss was lowest at epoch 13 and rose slowly afterwards, so the run was stopped during epoch 27. Val loss is not comparable across `--teacher` modes; compare runs with `test.sh`.

### Other options tried (not used for the results)

| Option | Effect |
|---|---|
| `--vg-per-epoch N` | use a random subset of N VG samples per epoch (presets with VG only) |
| `--augment` | bbox-preserving random crop (scale 0.6–1) + brightness/contrast jitter; no flip (texts contain left/right). Not compatible with `--teacher-cache` |
| `--warmup-epochs E` | linear warmup for E epochs, then per-step cosine |

On `--dataset steervit` with the bbox teacher none of these beat the plain recipe (PA within ±2pt, AHP mostly lower).

---

## Attention Distillation (`--attn-distil`)

With `--teacher steervit` or `--teacher both`, in addition to the output heatmap, the **Self-Attention (SA)** and **Cross-Attention (CA)** distributions of each Transformer block can also be distilled from the teacher.

### What is distilled

| Type | Source | Aggregation |
|------|--------|----------|
| **SA** | ViT self-attention in each block | CLS→patch attention averaged over heads → (B, N_patches) |
| **CA** | GatedCrossAttn in each block | patch→text attention averaged over heads and text tokens → (B, N_patches) |

The spatial sizes of the teacher (24×24) and the student (each model's grid: vit_tiny=14×14, efficientformerv2_s0=7×7, etc.) are aligned with bilinear interpolation and distilled with KL divergence.

### Loss composition

```
total_loss = heatmap_loss
           + attn_weight × (sa_weight × SA_loss + ca_weight × CA_loss)
```

### Examples

```bash
# Default weights (attn_weight=1.0, sa=1.0, ca=1.0)
python train.py --config configs/config.yaml --teacher steervit --attn-distil

# heatmap : attn = 1 : 0.5, SA only
python train.py --config configs/config.yaml --teacher steervit --attn-distil \
    --attn-weight 0.5 --ca-weight 0.0

# Also works in both mode
python train.py --config configs/config.yaml --teacher both --attn-distil \
    --attn-weight 1.0 --sa-weight 1.0 --ca-weight 0.5
```

> **Note**: attn-distil is ignored with `--teacher bbox` (SteerViT is not used).

### Log output

When `--attn-distil` is enabled, a breakdown is appended to each epoch's log line:

```
[  1/ 50] train=16.01  val=15.83  lr=3.00e-04  12.3s  hmap=5.46  sa=5.28  ca=5.28
```

`last_heatmap_loss` / `last_sa_loss` / `last_ca_loss` are also recorded in `history.json`.

### Impact on speed and memory

Compared with plain `--teacher steervit`, enabling attn-distil adds the following overhead:

| Item | Impact |
|------|------|
| Number of teacher forwards | unchanged (heatmap and attention are obtained in a single forward) |
| Teacher forward speed | slower, because Flash Attention is disabled in all blocks |
| Student forward speed | slower, because attention maps are collected from all blocks |
| VRAM | increases, because attention maps of all blocks are kept |

The teacher cache made by `tools/precompute_teacher.py` stores only the heatmap, so attention distillation always runs the teacher live.

---

## Teacher cache (`tools/precompute_teacher.py`)

With `--teacher steervit` / `both`, SteerViT runs on every training batch, which makes MiniPilot training ~3× slower. `tools/precompute_teacher.py` computes the SteerViT heatmap once for every train sample, and `--teacher-cache` reads it during training instead of running the teacher.

### What is stored

| File | Content | Shape | dtype |
|---------|------|------|-------|
| `soft.dat` | softmax heatmap (24×24, before resizing to the student grid) | (N, 576) | float16 |
| `meta.json` | `n_samples`, `teacher_grid`, `index_mode: "rows"`, `dataset`, `sub_rows`, image sizes, ckpt path, seed | — | JSON |
| `progress.json` | resume point while running (deleted when finished) | — | JSON |

- One row per **text**: RefCOCO / RefCOCO+ / RefCOCOg have several referring expressions per object and training samples one at random each epoch, so every expression gets its own row (`dataset.TeacherRowIndex`). Other datasets have one row per sample. For `--dataset steervit` this is 5,067,358 rows (RefCOCO 120,624 / RefCOCO+ 120,191 / RefCOCOg 80,512 / VG 4,310,348 / LVIS 337,608 / Mapillary 98,075).
- The teacher input is computed exactly as in live training (the 224px student image, through the image cache, bicubic to 336px, bf16). Cached and live heatmaps differ by L1 ≈ 0.017, the same as live vs. live with a different batch size (bf16 noise).
- SA / CA attention maps are not stored.

### Generate

```bash
CUDA_VISIBLE_DEVICES=0 python tools/precompute_teacher.py --dataset steervit \
    --img-cache /data2/kato/dataset/img_cache_224 \
    --steervit-ckpt ./pretrained_weights/steervit_dinov2_base.pth \
    --out /data2/kato/dataset/teacher_cache_steervit
```

If it is interrupted, run the same command again to continue from `progress.json`. `meta.json` is written only when every row is done.

| Option | Default | Description |
|-----------|-----------|------|
| `--dataset` | `steervit` | dataset or preset (must match training) |
| `--out` | (required) | output directory |
| `--steervit-ckpt` | (required) | SteerViT checkpoint |
| `--img-cache` | — | image cache (use the same one as in training) |
| `--full-img-size` | `224` | student input size, i.e. the image size the teacher receives during training |
| `--seed` | `42` | must match training |
| `--batch-size` / `--num-workers` | `256` / `4` | |
| `--max-rows` | — | compute only the first N rows (for testing; no `meta.json` is written) |

### Train with the cache

```bash
python train.py ... --dataset steervit --teacher steervit --teacher-cache /data2/kato/dataset/teacher_cache_steervit
```

When `--teacher-cache` is given:
- training batches carry the cache row of the chosen text and the heatmap is read from the cache; `train.py` checks at startup that the number of rows and the dataset name match the training data
- SteerViT is still loaded for validation and visualization, which run the teacher live (use `--max-val` to keep validation short)
- `--vg-per-epoch` works; `--augment` and `--max-train` do not (the images / row layout would no longer match)
- `--attn-distil` needs SA / CA in the cache, which this script does not produce. Caches in the old per-dataset format (`soft.dat` + `sa.dat` + `ca.dat`, indexed by sample, `MultiTeacherCache` for `--dataset all`) are still readable, but the script that made them is not in this repository

---

## Options

### train.py

| Option | Default | Description |
|-----------|-----------|------|
| `--config` | — | YAML config file (CLI arguments override) |
| `--text-encoder` | `distilroberta` | `distilroberta` / `tinybert-l6` / `tinybert-l4` / `minilm-l6` |
| `--vision-encoder` | `vit_tiny` | `vit_tiny` / `dinov3_vits` / `efficientformerv2_s0` / `fastvit_t8` / `mobilevit_xxs` |
| `--teacher` | `steervit` | teacher type: `steervit` / `bbox` / `both` |
| `--no-pretrained-backbone` | — | randomly initialize the vision backbone as well |
| `--dataset` | `refcoco` | `refcoco` / `refcoco+` / `refcocog` / `vg` / `gqa` / `lvis` / `mapillary` / `coco` / `all` / `steervit` |
| `--max-train` / `--max-val` | all | limit the number of samples (split evenly over the datasets of a preset) |
| `--epochs` | `50` | number of training epochs |
| `--batch-size` | `64` | batch size |
| `--grad-accum` | `1` | gradient accumulation steps (effective batch = batch size × this) |
| `--val-batch-size` | `16` | batch size of the val loader (the teacher runs live in val) |
| `--lr` | `3e-4` | initial learning rate |
| `--weight-decay` | `1e-2` | AdamW weight decay |
| `--warmup-epochs` | `0` | > 0: linear warmup + per-step cosine; 0: per-epoch cosine |
| `--vg-per-epoch` | — | random subset of VG samples per epoch (presets with VG) |
| `--augment` | off | bbox-preserving crop + brightness/contrast jitter |
| `--amp` | on | mixed precision (bf16 on GPUs that support it, otherwise FP16 + GradScaler) |
| `--num-workers` | `4` | DataLoader workers (each uses ~5–6GB RAM with the steervit preset) |
| `--seed` | `42` | random seed |
| `--resume` | — | resume from `<out>/last.pth` (optimizer / scheduler / history are restored) |
| `--out` | `./result/ckpts` | output directory |
| `--vis-every` | `5` | visualize heatmaps every N epochs (0 to disable) |
| `--vis-n` | `4` | number of probes collected automatically from the val set |
| `--vis-samples` | — | custom probe JSON |
| `--attn-distil` | off | enable SA / CA attention map distillation |
| `--attn-weight` | `1.0` | overall weight of the attention distillation loss |
| `--sa-weight` | `1.0` | weight of the SA loss |
| `--ca-weight` | `1.0` | weight of the CA loss |
| `--teacher-cache` | — | precomputed teacher cache (`tools/precompute_teacher.py`) |
| `--img-cache` | — | resized image cache (`tools/build_img_cache.py`) |
| `--coco-root` / `--vg-root` / `--gqa-root` / `--dam-root` / `--mapillary-root` | (config) | dataset root paths |
| `--steervit-ckpt` | (config) | SteerViT checkpoint path |

### test.py

| Option | Default | Description |
|-----------|-----------|------|
| `--config` | — | YAML config file |
| `--ckpt` | (required) | TinySteerViT checkpoint (.pth) |
| `--dataset` | `refcoco` | `refcoco` / `refcoco+` / `refcocog` / `vg` / `gqa` |
| `--split` | all splits | `val` / `testA` / `testB` (`val` only for refcocog, vg and gqa) |
| `--max-samples` | all | maximum number of samples per split |
| `--batch-size` | `64` | batch size |
| `--num-workers` | `4` | number of DataLoader workers |
| `--no-steervit` | — | skip the comparison with the SteerViT teacher |
| `--no-wrong-prompt` | — | skip the wrong-prompt control experiment |
| `--vision-encoder` | (ckpt) | override the value saved in the checkpoint |
| `--text-encoder` | (ckpt) | override the value saved in the checkpoint |
| `--log` | auto-generated | path of the JSON file to save results to |
| `--coco-root` | (config) | root path of the COCO dataset |
| `--vg-root` | (config) | root path of Visual Genome |
| `--gqa-root` | (config) | root path of GQA |
| `--steervit-ckpt` | (config) | SteerViT checkpoint path |

---

## Output

```
result/ckpts/
  best_model.pth     # checkpoint with the best val_loss (used for evaluation)
  history.json       # train/val loss per epoch (val also per dataset)
  logs/
    train.log          # timestamped log
    train_output.log   # full stdout (train.sh)
    test_output_best.log  # evaluation of best_model.pth (when run)
  vis/
    epoch_000.png    # before training (initial state)
    epoch_005.png
    ...
  epochs/epoch_XXX.pth  # per-epoch checkpoints  ┐ deleted when training finishes;
  last.pth              # full state for resume  ┘ kept only if the run was interrupted
```

Structure of `best_model.pth`:

```python
{
    "epoch":    int,
    "sv_state": dict,   # state_dict of connector + gated_cross_attn + lin_seg_head
    "val_loss": float,
    "args":     dict,   # all training arguments, including text_encoder / vision_encoder
}
```

`last.pth` additionally holds `optimizer`, `scheduler`, `scaler` and `best_val_loss`. Resume:

```bash
python train.py ... --resume ./result/ckpts/last.pth      # or RESUME=... bash train.sh ...
```

---

## Visualization

The column layout of each epoch's PNG depends on `--teacher`:

| `--teacher` | Col 1 | Col 2 | Col 3 | Col 4 |
|------------|-----|-----|-----|-----|
| `steervit` | full image + bbox | teacher (SteerViT) | student | — |
| `bbox`     | full image + bbox | teacher (bbox mask) | student | — |
| `both`     | full image + bbox | teacher (SteerViT) | teacher (bbox mask) | student |

- **full image + bbox**: input image with the text and the GT bbox drawn as a yellow box
- **teacher (SteerViT)**: heatmap produced by SteerViT from a 336px input (24×24 grid)
- **teacher (bbox mask)**: normalized patch-overlap distribution of the GT bbox (14×14 grid)
- **student**: output heatmap of TinySteerViT (14×14 grid)

To use custom probes:

```json
[
  {"img_path": "/path/to/image.jpg", "text": "person on the left", "bbox": [0.1, 0.2, 0.6, 0.9]},
  {"img_path": "/path/to/image2.jpg", "text": "red car"}
]
```

`bbox` is `[x1, y1, x2, y2]` in relative coordinates. If omitted, `[0, 0, 1, 1]` (the whole image) is used.

```bash
python train.py --config configs/config.yaml --vis-samples probes.json --vis-every 1
```

---

## Evaluation (CORE Benchmark)

As a proxy for the CORE (COnditional REtrieval) benchmark from the paper (arXiv:2604.02327),
Pointing Accuracy is measured on RefCOCO / RefCOCO+ / RefCOCOg / Visual Genome / GQA.

The text encoder is restored automatically from the checkpoint.

### Metrics

| Metric | Description |
|------|------|
| **PA** (Pointing Accuracy) | hit if the center of the argmax heatmap patch is inside the GT bbox |
| **AHP** (Avg Heatmap Precision) | fraction of heatmap mass inside the GT bbox |
| **PA_wrong** | PA when the text prompts are shuffled |
| **ΔPA** | PA − PA_wrong (larger = more text-dependent) |

### Examples

```bash
# All datasets (RefCOCO / RefCOCO+ / RefCOCOg / VG / GQA, without the SteerViT comparison); used for the Result tables
bash test.sh ./result/ckpts_minipilot_steervit_distill/best_model.pth

# Evaluate using the paths in config.yaml
python test.py --config configs/config.yaml --ckpt ./result/ckpts_picopilot_all/best_model.pth

# Specify a split
python test.py --config configs/config.yaml --ckpt ./result/ckpts_picopilot_all/best_model.pth --split val

# Switch datasets
python test.py --config configs/config.yaml --ckpt ./result/ckpts_picopilot_all/best_model.pth --dataset refcoco+
python test.py --config configs/config.yaml --ckpt ./result/ckpts_picopilot_all/best_model.pth --dataset vg
python test.py --config configs/config.yaml --ckpt ./result/ckpts_picopilot_all/best_model.pth --dataset gqa

# Limit the number of samples for a quick check
python test.py --config configs/config.yaml --ckpt ./result/ckpts_picopilot_all/best_model.pth --max-samples 500

# Skip the comparison with SteerViT (TinySteerViT only)
python test.py --config configs/config.yaml --ckpt ./result/ckpts_picopilot_all/best_model.pth --no-steervit
```

---

## File structure

```
MiniPilot/
  configs/                # default settings for all parameters and paths (config.yaml / config_tiny.yaml / config_distill.yaml)
  model.py                # GatedCrossAttn / TinyViTBackbone / EfficientFormerV2Backbone
                          # FastViTBackbone / MobileViTXXSBackbone / TinySteerViT
                          # TeacherCache / MultiTeacherCache / MaskCache
                          # AttnDistilLoss / HeatmapSoftCELoss
                          # TEXT_ENCODERS / VISION_ENCODERS
  dataset.py              # RefCOCOLocalDataset / COCODetDataset / VGRegionDataset / GQASceneGraphDataset / DAMDataset
                          # DATASET_PRESETS / build_loaders / image cache
                          # TeacherRowIndex / _TeacherRowWrapper (teacher-cache rows)
                          # _CappedConcatSampler (--vg-per-epoch) / _AugmentWrapper (--augment)
  train.py                # training script
  test.py                 # CORE benchmark evaluation script
  tools/
    build_img_cache.py    # resized image cache (--img-cache)
    precompute_teacher.py # SteerViT teacher cache (--teacher-cache)
    precompute_mask.py    # object-mask coverage cache (--mask-cache)
    eval_by_type.py       # PA / AHP by expression type (spatial, color, short, long, …) vs SteerViT
    plot_model_size.py    # assets/model_size_comparison.png (size / FLOPs / mean PA vs SteerViT)
  requirements.txt        # requirements
  train.sh                # training (bash train.sh <minipilot|nanopilot|picopilot|femtopilot> [dataset])
  test.sh                 # evaluation on all datasets (bash test.sh <ckpt_path>)
```
