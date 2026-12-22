<p align="center">
  <img src="assets/minipilot_logo.svg" alt="MiniPilot logo" width="600">
</p>


## Highlights

<p align="center">
  <img src="assets/model_size_comparison.png" alt="Model size comparison" width="100%">
</p>
<p align="center">
  <img src="assets/heatmap_examples.png" alt="DINOv3 attention and heatmaps for a text, visual and audio prompt" width="100%">
</p>

- **Smaller**: 10.7% of SteerViT's parameters and 7.9% of its FLOPs. Only 5.6M parameters are trained.
- **More accurate**: MiniPilot reaches a higher mean PA and AHP distilled from SteerViT. 
- **Multimodality**: the same frozen MiniPilot can be prompted with a text, a box in another image or a sound clip.
- **Trains on one consumer GPU**: everything trains on a single RTX 4090 (24GB).


## Model

| Name | Prompt | Vision Encoder | Prompt Encoder | Grid | `d_vis` | Params (trainable) |
|------|--------|---------------|----------------|------|---------|--------------------|
| **MiniPilot** | text | DINOv3 ViT-S/16 (`dinov3_vits`) | MiniLM-L6 (`minilm-l6`) | 14×14 (196) | 384 | ~5.6M |
| **MiniPilot + omni prompt** (experimental) | bbox in another image (224px crop) or sound clip | DINOv3 ViT-S/16, frozen MiniPilot | MiniLM-L6 itself (shared frozen attention, one FFN copy per modality) | 14×14 (196) | 384 | ~17.4M |

MiniPilot also says whether the prompt is in the image at all: σ(log mean exp of the patch logits) is the probability that the object is present (see [Presence](#presence-is-the-object-in-the-image)). This needs no extra parameters.

The omni prompt model (experimental) feeds an image crop or a sound into MiniLM-L6 itself and reuses MiniPilot's frozen text connector, GCA and seg head, so all three prompt types go through one GCA. It trains a copy of the MiniLM FFNs and an input stem per modality, with the same presence loss, so it also says whether the object of the reference box or the sound is in the image. Details are in [Omni prompt](#omni-prompt-toolstrain_omnipy-experimental).

In the figure at the top, the same prompt ("airplane", a reference box, an airplane sound) is put on two images with an airplane and two without (a train, a cat). The prompt columns show (z − median of the image)⁺ · σ(s) on one color scale: the shape of the heatmap, scaled by the probability that the object is present. With the presence loss, the logits of an image that contains the object are raised as a whole, background included, so the raw logits would color the background too. The visual and audio columns come from the omni prompt model. Made with `tools/vis_teaser.py`.

```bash
# MiniPilot (GCA in blocks 6–11 with 8 heads, MLP connector, SteerViT teacher sharpened by the object mask,
# presence loss; needs the image, teacher and mask caches and the presence index, see "Training MiniPilot" below)
python train.py --config configs/config.yaml --vision-encoder dinov3_vits --text-encoder minilm-l6 \
    --dataset steervit --teacher steervit --epochs 15 --batch-size 256 --grad-accum 2 \
    --img-cache /data2/kato/dataset/img_cache_224 \
    --teacher-cache /data2/kato/dataset/teacher_cache_steervit \
    --mask-cache /data2/kato/dataset/mask_cache_steervit --mask-eps 0.1 \
    --presence-index ./result/presence_index --presence-weight 0.5 --presence-batch 64 \
    --steervit-ckpt ./pretrained_weights/steervit_dinov2_base.pth \
    --gca-mask --gca-pos pre --gca-blocks 6-11 --gca-heads 8 --connector mlp \
    --out ./result/ckpts_minipilot

# MiniPilot + omni prompt (on top of the MiniPilot checkpoint; needs the VP, audio and log-mel caches, see "Omni prompt" below)
# image prompt
python tools/train_omni.py --image-only --img-stem conv --ref-size 224 \
    --base-ckpt ./result/ckpts_minipilot/best_model.pth \
    --out ./result/ckpts_omni_img --epochs 20 --epoch-steps 2000 --batch-size 128 --lr 3e-4 \
    --presence-weight 0.5 --align-weight 1.0 --distill-weight 1.0
# audio prompt
python tools/train_omni.py --audio-only --img-stem conv --ref-size 224 \
    --base-ckpt ./result/ckpts_minipilot/best_model.pth --ap-cache /data2/kato/dataset/ap_cache_fsd50k_gen \
    --out ./result/ckpts_omni_aud --epochs 10 --epoch-steps 2000 --batch-size 128 --lr 3e-4 \
    --presence-weight 0.5 --align-weight 1.0 --distill-weight 1.0
```

## Result

Results of the CORE benchmark proxy evaluation (`test.sh`, best-val-loss checkpoint). Values are in %; bold marks the best value in each column. The intermediate models, pilots and analyses behind MiniPilot are in [docs/ablation.md](docs/ablation.md).

- **MiniPilot**: DINOv3 ViT-S/16 + MiniLM-L6 (both frozen), GCA in blocks 6–11 with 8 heads, MLP connector, distilled from the SteerViT heatmap sharpened by the object mask, plus the presence loss on image–text pairs whose object is absent (see [Training MiniPilot](#training-minipilot)). Trained on `--dataset steervit` (RefCOCO/+/g, VG, LVIS, Mapillary; no GQA) for 15 epochs, best val loss at epoch 13. The model without the presence loss is in [docs/ablation.md](docs/ablation.md); the presence loss raises PA on 6 of 9 sets (+0.2–0.9pt; −0.2 / −0.6 / −0.2pt on RefCOCO testB, RefCOCO+ testB and RefCOCOg) and AHP on all of them except RefCOCO+ testB (unchanged). The visual / audio prompt models below are built on this MiniPilot checkpoint and also trained with the presence loss.
- **SteerViT**: the original pretrained model (`steervit_dinov2_base.pth`, 336px input, 24×24 grid), evaluated with the same script.

- **PA** (Pointing Accuracy): fraction of samples where the center of the heatmap's argmax patch falls inside the GT bbox (↑)
- **AHP** (Avg Heatmap Precision): fraction of heatmap mass inside the GT bbox (↑)
- **PA_wrong**: PA when the text prompts are shuffled. The larger the gap to PA, the more the model relies on the text to localize

### PA (%)

| Model | RefCOCO val | RefCOCO testA | RefCOCO testB | RefCOCO+ val | RefCOCO+ testA | RefCOCO+ testB | RefCOCOg val | VG val | GQA val | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SteerViT (original) | 87.9 | 89.6 | 85.3 | 80.4 | 86.3 | **74.3** | 84.2 | 71.1 | 53.0 | 79.1 |
| **MiniPilot** | **91.3** | **92.7** | **88.8** | **80.9** | **87.0** | 73.7 | **85.0** | **73.1** | **59.0** | **81.3** |

### AHP (%)

| Model | RefCOCO val | RefCOCO testA | RefCOCO testB | RefCOCO+ val | RefCOCO+ testA | RefCOCO+ testB | RefCOCOg val | VG val | GQA val | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SteerViT (original) | 80.1 | 84.2 | 75.4 | **74.9** | **82.2** | **66.5** | **78.0** | **61.6** | 47.9 | 72.3 |
| **MiniPilot** | **84.4** | **87.3** | **81.3** | 74.3 | 80.6 | **66.5** | 77.0 | 61.5 | **51.4** | **73.8** |

### PA_wrong (%)

| Model | RefCOCO val | RefCOCO testA | RefCOCO testB | RefCOCO+ val | RefCOCO+ testA | RefCOCO+ testB | RefCOCOg val | VG val | GQA val |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SteerViT (original) | 26.0 | 28.7 | 29.2 | 28.1 | 28.8 | 30.5 | 32.6 | 23.5 | 18.2 |
| **MiniPilot** | 20.4 | 23.7 | 23.2 | 23.7 | 24.2 | 26.2 | 31.9 | 23.4 | 17.7 |


### Model size and compute (vs. SteerViT)

| Model | Vision / Prompt encoder | Total params | Trainable | FLOPs (B=1) | RefCOCO val PA |
|---|---|---:|---:|---:|---:|
| SteerViT (original) | DINOv2 ViT-B/14 / RoBERTa-large | 464.4M | 23.1M | 135.76G (336px) | 87.9 |
| **MiniPilot** | DINOv3 ViT-S/16 / MiniLM-L6 | 49.9M (10.7%) | 5.62M | 10.74G (7.9%) | 91.3 |
| **MiniPilot + visual prompt** | DINOv3 ViT-S/16 / the same DINOv3 (112px crop) | 27.2M (5.9%) | 5.63M | 12.99G (9.6%) | — |
| **MiniPilot + audio prompt** | DINOv3 ViT-S/16 / EfficientAT mn10_as (10 s clip) | 31.1M (6.7%) | 6.51M | 11.59G (8.5%) | — |


### Presence (is the object in the image?)

The presence score is s = log mean exp(z) over the patch logits z, and σ(s) is the probability that the object is in the image (present if s > 0). It is evaluated on images not used for training (`tools/eval_presence.py`):

- **presence val**: 2,000 COCO val2017 images, each with one category name that is in the image, one that is not, and one RefCOCO expression for a category that is not (6,000 pairs)
- **RefCOCO val**: the 3,811 val expressions (present)

| Model | AUROC present vs absent name | AUROC present name vs absent expression | AUROC RefCOCO expression vs absent expression | Accuracy (s > 0) | Present name | Absent name | Absent expression | RefCOCO expression | Accuracy (best threshold) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SteerViT (original) | 89.9 | 83.3 | 95.8 | 74.4 | 33.2 | **98.4** | 91.8 | 85.9 | 80.7 |
| MiniPilot without the presence loss | 89.2 | 82.3 | 97.9 | 71.3 | 92.8 | 65.3 | 55.9 | **99.6** | 79.1 |
| **MiniPilot** | **98.8** | **99.6** | **99.9** | **95.4** | **95.0** | 93.6 | **97.6** | 99.0 | **95.6** |

Accuracy columns are the fraction of pairs the threshold s > 0 classifies correctly; "best threshold" picks the threshold with the highest accuracy on presence val (SteerViT −2.14, MiniPilot without the presence loss 1.43, MiniPilot 0.76).

- Without the presence loss, MiniPilot (and SteerViT) still points at something for most prompts that are not in the image: the softmax heatmap loss does not depend on the overall height of the logits, so nothing trains it. Even with the best threshold, both models classify only ~80% of the pairs correctly.
- With the presence loss, an absent expression such as "blocked cell phone left" or "clearest meter" gets σ(s) ≈ 0, while 99.0% of the RefCOCO expressions stay above 0.5 (−0.6pt).

<p align="center">
  <img src="assets/presence_examples.png" alt="Heatmaps for a present name, an absent name and an absent expression: SteerViT, MiniPilot without the presence loss and MiniPilot" width="100%">
</p>

Columns: SteerViT, MiniPilot without the presence loss and MiniPilot, each with a category name that is in the image, one that is not, and an expression for a category that is not. The opacity of each heatmap is σ(s) and the title shows p = σ(s), green when correct (p > 0.5 for a present prompt, ≤ 0.5 otherwise). SteerViT's σ(s) is low even for objects in the image (its best threshold is s > −2.14), so its heatmaps are faint. Made with `tools/vis_presence.py`.


### Visual prompt

| Model | Train data | COCO PA | COCO AHP | LVIS PA | LVIS AHP | Mapillary PA | Mapillary AHP |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniPilot, text prompt (category name) | — | **86.6** | 76.7 | **81.9** | 69.2 | 53.9 | 53.7 |
| **region, 112px crop** | COCO + LVIS + Mapillary, 10 ep | 83.3 | **79.9** | 75.2 | **71.9** | **67.1** | **68.5** |

Presence on the same val targets, each paired with one fixed reference (or category name) of a category that is not in the target image (the negatives of `tools/build_vp_neg.py`):

| Model | COCO AUROC | COCO accuracy | LVIS AUROC | LVIS accuracy | Mapillary AUROC | Mapillary accuracy |
|---|---:|---:|---:|---:|---:|---:|
| MiniPilot, text prompt (category name) | **98.8** | **94.5** | **96.3** | **87.3** | 84.3 | 70.9 |
| **region, 112px crop** | 97.0 | 90.0 | 94.0 | 85.0 | **92.1** | **81.4** |

Accuracy is the fraction of present / absent pairs classified correctly with s > 0. Without the presence loss, the visual prompt model reached PA 83.2 / 75.1 / 67.0 and AHP 79.7 / 71.8 / 68.3 on COCO / LVIS / Mapillary, so the presence loss leaves the heatmaps unchanged (+0.1 to +0.2pt).



### Audio prompt (FSD50K clip)

| Prompt | PA | AHP | PA (category mean) | AHP (category mean) | Presence AUROC | Presence accuracy |
|---|---:|---:|---:|---:|---:|---:|
| MiniPilot, text prompt (category name) | **91.1** | **83.8** | **80.6** | 69.8 | **99.4** | **95.9** |
| **audio, mn10 tokens + random token spans** (`--crop-min 0.3`) | 84.2 | 81.0 | 74.4 | **70.4** | 93.2 | 84.4 |

Eval clips (FSD50K eval), presence negatives as in the visual prompt (a clip of a category that is not in the image). `best_model.pth` is chosen by val L_heat + 0.5 · BCE, which was lowest after epoch 1; later epochs reach AHP 84–85 and presence AUROC ~95 on the val clips while the val loss rises. Without the presence loss (best at epoch 2), the audio prompt model reached PA 84.1, AHP 83.5, category-mean PA 73.5 and AHP 73.1.

### Omni prompt (experimental)

The image prompt is evaluated on the visual-prompt val targets and the audio prompt on the FSD50K eval clips, with the same targets and presence negatives as above. Both checkpoints are loaded into one model (`--eval-only --resume-image … --resume-audio …`); the GCA and seg head are MiniPilot's text ones for all rows marked "omni".

| Prompt | COCO PA | COCO AHP | LVIS PA | LVIS AHP | Mapillary PA | Mapillary AHP |
|---|---:|---:|---:|---:|---:|---:|
| MiniPilot, text prompt (category name) | **86.6** | 76.7 | **81.9** | 69.2 | 53.9 | 53.7 |
| visual prompt (region, 112px crop) | 83.3 | **79.9** | 75.2 | **71.9** | **67.1** | **68.5** |
| omni, image crop in MiniLM (224px, conv stem) | 78.0 | 73.8 | 66.9 | 63.0 | 63.8 | 64.5 |

| Prompt | COCO AUROC | COCO accuracy | LVIS AUROC | LVIS accuracy | Mapillary AUROC | Mapillary accuracy |
|---|---:|---:|---:|---:|---:|---:|
| MiniPilot, text prompt (category name) | **98.8** | **94.5** | **96.3** | **87.3** | 84.3 | 70.9 |
| visual prompt (region, 112px crop) | 97.0 | 90.0 | 94.0 | 85.0 | **92.1** | **81.4** |
| omni, image crop in MiniLM (224px, conv stem) | 94.0 | 85.0 | 88.8 | 78.5 | 88.6 | 76.8 |

| Prompt | PA | AHP | PA (category mean) | AHP (category mean) | Presence AUROC | Presence accuracy |
|---|---:|---:|---:|---:|---:|---:|
| MiniPilot, text prompt (category name) | **91.1** | **83.8** | **80.6** | 69.8 | **99.4** | **95.9** |
| audio prompt (mn10 tokens) | 84.2 | 81.0 | 74.4 | **70.4** | 93.2 | 84.4 |
| omni, log-mel in MiniLM | 80.4 | 78.1 | 68.1 | 65.6 | 87.2 | 79.0 |

The image checkpoint is from epoch 20 of 20 (the val loss was still falling). The audio checkpoint is from epoch 2 of 10: the val loss rises after that even with the generated clips. It was trained with the 16×16 patch stem at 112px, which the audio path does not use; the evaluation skips the image-stem weights of the audio checkpoint when their shapes differ. A second audio run with the conv stem settings (which only changes the random initialization of the audio path) also stopped at epoch 2 and reached PA 78.1, AHP 77.0, category-mean PA 65.9 and AHP 64.6, presence AUROC 85.9, so the audio numbers vary by about 2pt between runs.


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
python train.py --config configs/config.yaml --vision-encoder efficientformerv2_s0 --out ./result/ckpts_efficientformer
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
| `steervit` (default) | SteerViT heatmap (optionally sharpened by the object mask, `--mask-cache`) | yes (or a teacher cache) | MiniPilot (with `--mask-cache`) |
| `bbox` | patch-overlap area of the GT bbox | no | `train.sh` baseline |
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

Use `steervit` with `--mask-cache` (the MiniPilot recipe). In pilots, `steervit` beat `bbox` by +1.3–4.3pt PA, and adding `--mask-cache` raised PA on all 9 sets and AHP by +6.8–9.4pt on RefCOCO; details in [docs/ablation.md](docs/ablation.md#teacher-pilots).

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
# bash train.sh minipilot [dataset=all]
CUDA_VISIBLE_DEVICES=0 IMG_CACHE=/data2/kato/dataset/img_cache_224 bash train.sh minipilot steervit
```

`train.sh` fixes `--text-encoder minilm-l6 --teacher bbox --epochs 15 --num-workers 4` and a per-model batch size (MiniPilot: 256 × grad-accum 2). It is the bbox-teacher baseline; for the current MiniPilot see [Training MiniPilot](#training-minipilot). The output goes to `./result/ckpts_<model>` (`all`) or `./result/ckpts_<model>_<dataset>`. Environment variables:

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

### Training MiniPilot

```bash
# 1. Image cache (once)
python tools/build_img_cache.py --dataset steervit --size 224 --out /data2/kato/dataset/img_cache_224

# 2. SteerViT heatmaps for all train rows (once; ~2.5h on one 24GB GPU, 5.8GB)
CUDA_VISIBLE_DEVICES=0 python tools/precompute_teacher.py --dataset steervit \
    --img-cache /data2/kato/dataset/img_cache_224 \
    --steervit-ckpt ./pretrained_weights/steervit_dinov2_base.pth \
    --out /data2/kato/dataset/teacher_cache_steervit

# 3. Object-mask coverage for the same rows (once; CPU, ~55 min)
python tools/precompute_mask.py --dataset steervit --out /data2/kato/dataset/mask_cache_steervit \
    --teacher-cache /data2/kato/dataset/teacher_cache_steervit

# 4. Presence index (once; CPU): present / absent category names for each train image, absent expressions, val pairs
python tools/build_presence_index.py --out ./result/presence_index

# 5. Train (15 epochs, ~2h per epoch on one GPU) and evaluate the best checkpoint
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/config.yaml \
    --vision-encoder dinov3_vits --text-encoder minilm-l6 --teacher steervit --dataset steervit \
    --epochs 15 --batch-size 256 --grad-accum 2 --num-workers 4 \
    --img-cache /data2/kato/dataset/img_cache_224 \
    --teacher-cache /data2/kato/dataset/teacher_cache_steervit \
    --mask-cache /data2/kato/dataset/mask_cache_steervit --mask-eps 0.1 \
    --presence-index ./result/presence_index --presence-weight 0.5 --presence-batch 64 \
    --steervit-ckpt ./pretrained_weights/steervit_dinov2_base.pth \
    --gca-mask --gca-pos pre --gca-blocks 6-11 --gca-heads 8 --connector mlp \
    --out ./result/ckpts_minipilot
bash test.sh ./result/ckpts_minipilot/best_model.pth
python tools/eval_presence.py --ckpts steervit ./result/ckpts_minipilot/best_model.pth --names steervit minipilot \
    --steervit-ckpt ./pretrained_weights/steervit_dinov2_base.pth
```

**Presence loss** (`--presence-index`): the softmax heatmap loss does not depend on the overall height of the patch logits z, so the model is free to use it for "is the object here at all". With s = log mean exp(z), the loss is L_heat + w · BCE(σ(s), y), where the normal training rows have y = 1 and each micro-batch adds `--presence-batch` pairs from the presence index (223k train images, 1,217 names): 2/3 absent (y = 0; half category names, half RefCOCO/+/g train expressions of a category that is not in the image) and 1/3 present names (y = 1). Absent names come from the COCO / LVIS annotations (LVIS `neg_category_ids` are verified absent), from VG with a co-occurrence filter (0.047% error, `tools/vg_neg_check.py`) and from the Mapillary panoptic masks. RefCOCO/+/g val/test and COCO val2017 images are excluded. The best checkpoint is selected by val L_heat + w · BCE on the fixed presence val pairs.

With the caches, the SteerViT checkpoint is used only for the val loss (computed against the unsharpened SteerViT heatmap) and the visualizations. Val loss is not comparable across teachers; compare runs with `test.sh`. Options that were tried and did not help (`--vg-per-epoch`, `--augment`, `--warmup-epochs`) are listed in [docs/ablation.md](docs/ablation.md#training-options-that-did-not-help).

---

## Visual prompt (`tools/train_vp.py`)

`VisualPromptPilot` (in `model.py`) prompts MiniPilot with **a bbox in another image** instead of text: given a reference image with a box around an object, it outputs a heatmap over the target image for every object of the same category. MiniPilot stays frozen. A separate set of GCA layers (`vp_gca`, blocks 6–11) and a seg head are trained on top of it, about 5.6M parameters. The reference goes through the same frozen DINOv3, and the patch tokens inside the box become the GCA keys and values (`--encoder region`). With `--ref-mode crop`, the reference is the box cut out of the original image (+10% context on each side) at 112px, so small objects keep their detail.

- **Teacher**: mask coverage (14×14) of all instances of that category in the target, normalized to a distribution (soft CE).
- **Reference**: in training, a random box of the same category from a different image, redrawn every epoch. In val, one fixed box per target (seed 0).
- **Metrics**: PA (the peak patch falls inside a GT box of the category) and AHP (heatmap mass on patches that overlap those boxes).
- **Presence** (`--presence-weight 0.5`): as in MiniPilot, L_heat + w · BCE(σ(s), y) with s = log mean exp of the patch logits. Half of each batch (`--neg-ratio 0.5`) also gets a reference of a category that is not in the target image (y = 0). Absent categories come from `tools/build_vp_neg.py`: COCO categories without any annotation in the image, LVIS `neg_category_ids`, and Mapillary thing classes without a segment.

### Data (`tools/precompute_vp.py --source`)

| Source | Categories | Train targets | Val targets | Teacher | Notes |
|---|---|---|---|---|---|
| `coco` (COCO 2017) | 80 | 273,077 | 12,478 | polygon / RLE masks | train excludes the RefCOCO / + / g val and test images |
| `lvis` (LVIS v1) | 1,203 | 230,426 | 11,214 | polygon masks | val uses only val2017 images; not-exhaustive categories are never targets |
| `mapillary` (Vistas v2.0, thing classes) | 70 | 71,325 | 7,868 | filled bboxes (no masks on disk) | size threshold applied after scaling the long side to 640px |

A target is an (image, category) pair with at least one non-crowd instance of ≥32² px whose category also has a reference in another image.

```bash
# 1. Reference / target index and teacher coverage (CPU), then the reference crops
python tools/precompute_vp.py --source coco      --out /data2/kato/dataset/vp_cache_coco
python tools/precompute_vp.py --source lvis      --out /data2/kato/dataset/vp_cache_lvis
python tools/precompute_vp.py --source mapillary --out /data2/kato/dataset/vp_cache_mapillary
python tools/build_vp_crops.py --vp-cache /data2/kato/dataset/vp_cache_coco   # likewise for lvis / mapillary
python tools/build_vp_neg.py --source coco --out /data2/kato/dataset/vp_cache_coco   # absent categories, likewise
# 2. Add the target images that are not in the image cache yet (the Mapillary images)
python tools/build_img_cache.py --out /data2/kato/dataset/img_cache_224 \
    --vp-cache /data2/kato/dataset/vp_cache_coco,/data2/kato/dataset/vp_cache_lvis,/data2/kato/dataset/vp_cache_mapillary
# 3. Train on all three (10 epochs, ~30–40 min per epoch on one RTX 4090 once the crops are in the page cache)
python tools/train_vp.py --encoder region --ref-mode crop --ref-size 112 \
    --base-ckpt ./result/ckpts_minipilot/best_model.pth \
    --vp-cache /data2/kato/dataset/vp_cache_coco,/data2/kato/dataset/vp_cache_lvis,/data2/kato/dataset/vp_cache_mapillary \
    --img-cache /data2/kato/dataset/img_cache_224 --presence-weight 0.5 \
    --out ./result/ckpts_vp_mix_crop112 --epochs 10 --batch-size 256 --lr 3e-4
# Text-prompt baseline on the same val targets (prompt = category name): add --text-baseline
# Evaluate only: add --eval-only --resume <ckpt>. Resume a stopped run: add --resume <out>/last.pth
```

With several caches, `--vp-cache` takes a comma-separated list. Their train sets are concatenated, each val set is evaluated separately, and `best_model.pth` is chosen by the mean of the val losses. On `--resume`, `history.json` keeps the earlier epochs and the optimizer state is restored, if the checkpoint has one.

The results are in [Result → Visual prompt](#visual-prompt). `tools/vis_vp.py` draws sample heatmaps (see `analysis/vp_crop112/`).

---

## Audio prompt (`tools/train_ap.py`)

`AudioPromptPilot` (in `model.py`) prompts MiniPilot with **a sound clip**: given a clip from FSD50K (a dog barking, a toilet flushing, …), it outputs a heatmap over an image for every object of that category. The pairs are formed by category only, so the task is to recognize what makes the sound and point at it. It has the same shape as the visual-prompt region encoder. Each clip goes through the frozen EfficientAT mn10_as (AudioSet-trained). Its last feature map, averaged over frequency, gives a token sequence of about 3 tokens per second (960-d, first 10 s, at most 32 tokens). A LayerNorm + 2-layer MLP connector turns these into the keys and values of a separate GCA set (blocks 6–11), initialized from the text GCA. MiniPilot stays frozen.

- **Clips** (`tools/audio_class_map.json`): FSD50K labels map to COCO / LVIS categories, for example Bark → dog, Speech → person, Toilet_flush → toilet, Strum → guitar. COCO is used when it has the category, because LVIS annotates the same train2017 / val2017 images. A clip is used when its leaf labels all map to the same category. Leaf labels are those that are not an ancestor of another label of the clip in the AudioSet ontology. Generic labels such as Music, Engine and Vehicle are ignored. Clips with any other sound are dropped.
- **Targets and teacher**: the targets of that category in the existing VP caches (`vp_cache_coco`, `vp_cache_lvis`). The teacher is the same mask-coverage distribution as in the visual prompt.
- **Categories**: a category is kept when it has at least 20 / 3 / 5 clips in train / val / eval and at least 50 / 5 train / val targets. This leaves 28 categories (19 COCO, 9 LVIS). Most instruments and tools drop out because LVIS has almost no images of them (drum 24, cymbal 7, violin 6 train targets).

| Split | Clips | Targets | Use |
|---|---:|---:|---|
| train | 13,615 (dev, train) | 120,748 (train2017) | training |
| val | 1,559 (dev, val) | 5,409 (val2017) | `best_model.pth` selection |
| eval | 3,576 (FSD50K eval) | the same 5,409 | final numbers (`--eval-only`) |

- **Sampling**: person has 46% of the targets and 44% of the clips. Each training sample therefore draws a category with probability ∝ √(target count), then a target and a training clip of that category. One epoch is 120,000 samples. Val and eval pair each target with one fixed clip (seed 0).
- **Metrics**: PA / AHP as in the visual prompt, averaged over targets and over categories.
- **Presence** (`--presence-weight 0.5`): as in the visual prompt, with a clip of a category that is not in the image as the negative. The absent categories are the same `neg.npz` lists, limited to the 28 categories with clips.

```bash
# 0. FSD50K (dev / eval audio, ground truth, metadata) in /data2/kato/dataset/fsd50k, the AudioSet ontology in
#    /data2/kato/dataset/audioset_ontology/ontology.json, EfficientAT cloned to /data2/kato/EfficientAT and
#    pretrained_weights/mn10_as_mAP_471.pt from its v0.0.1 release
# 1. Clip / target index (CPU, a few seconds), then the mn10 tokens (~5 min on one GPU, 1.2GB)
python tools/precompute_audio.py --stage index --out /data2/kato/dataset/ap_cache_fsd50k
python tools/precompute_audio.py --stage tok   --out /data2/kato/dataset/ap_cache_fsd50k
# 2. Train (10 epochs, ~3 min per epoch on one GPU), then evaluate the best checkpoint on the eval clips
python tools/train_ap.py --base-ckpt ./result/ckpts_minipilot/best_model.pth --presence-weight 0.5 \
    --out ./result/ckpts_ap_mn10_crop --crop-min 0.3
python tools/train_ap.py --base-ckpt ./result/ckpts_minipilot/best_model.pth --presence-weight 0.5 \
    --out ./result/ckpts_ap_mn10_crop --eval-only --resume ./result/ckpts_ap_mn10_crop/best_model.pth
# Text-prompt baseline on the same targets (prompt = category name)
python tools/train_ap.py --base-ckpt ./result/ckpts_minipilot/best_model.pth --presence-weight 0.5 \
    --out ./result/ckpts_ap_mn10_crop --text-baseline
# Sample heatmaps (one target per category)
python tools/vis_ap.py --ckpt ./result/ckpts_ap_mn10_crop/best_model.pth --out ./analysis/ap
```

The mel front end in `precompute_audio.py` reproduces EfficientAT's `AugmentMelSTFT` in eval mode without torchaudio, because the installed torchaudio does not load against torch 2.10. It is computed in fp32: in fp16 the power spectrum of loud clips overflows. On 500 FSD50K eval clips, mn10's top-1 / top-5 over the 200 FSD50K classes is 43.8 / 61.4% with this front end. Variants without pre-emphasis or normalization score lower.

The results are in [Result → Audio prompt](#audio-prompt-fsd50k-clip). `analysis/ap/` shows a spectrogram, the audio-prompt heatmap and the text-prompt heatmap for one target per category.

---

## Omni prompt (`tools/train_omni.py`, experimental)

`OmniPromptPilot` (in `model.py`) prompts MiniPilot with **a bbox crop or a sound clip fed into MiniLM-L6 itself**, instead of a separate prompt encoder. It follows OmniDeBERTa (arXiv 2612.11176), which turns a text encoder into a multimodal one. The image crop goes in as raw pixels and the sound as a log-mel spectrogram. The MiniLM output then goes through MiniPilot's frozen **text** connector, GCA and seg head, so all three prompt types share one GCA and one head. MiniPilot stays frozen.

- **Image input**: the reference crop at 224px → a convolutional stem (five 3×3 stride-2 convs, 48→96→192→384→384 ch with BN + ReLU, and a 1×1 conv; Xiao et al. 2021) → 7×7 = 49 tokens → LayerNorm, + row / column embeddings + a learned vector on the tokens inside the box. The sequence is `[CLS] [IMG] p1 … p49 [/IMG] [SEP]`.
- **Audio input**: 16 kHz, 128-bin log-mel (hop 10 ms, first 10 s, `tools/precompute_mel.py`) → two 3×3 stride-2 convs → Linear → LayerNorm, one token per 40 ms. The sequence is `[CLS] [AUD] f1 … [/AUD] [SEP]`.
- **MiniLM**: self-attention is shared with the text path and frozen. The FFN of each of the 6 layers is copied once per modality and trained (fixed routing, OmniDeBERTa §3.4). A text prompt still runs through the original MiniLM.
- **Losses** (per modality): L = L_heat + 0.5 · L_pres + 1.0 · L_align + 1.0 · L_dist.
  - L_heat / L_pres: the same teacher (mask coverage of all instances of the category) and presence loss as the visual / audio prompt models.
  - L_align = 1 − cos(e, t): e is the mean-pooled MiniLM output of the prompt, t the MiniLM sentence embedding of the category name.
  - L_dist: 1 − cos per token against frozen teacher features, used only during training. For the image, the predicted features are matched to the frozen DINOv3 patch features of the crop (14×14 average-pooled to 7×7). For audio, eight 40 ms tokens are averaged and matched to the mn10 token of the same 320 ms.
- **Training**: image and audio are trained in separate runs (`--image-only`, `--audio-only`) on the same architecture. Each run picks its own best checkpoint by its val loss (`best_image.pth`, `best_audio.pth`), and `--eval-only --resume-image … --resume-audio …` evaluates both in one model.
- **Extra audio data** (`tools/gen_audio.py`): many categories have fewer than 150 training clips, and the audio side overfits after 1–2 epochs. 200 clips per category are generated with AudioLDM2 (`cvssp/audioldm2`) from 4–10 text descriptions per category. A generated clip is kept when frozen mn10 scores its category at least as high as the 20th percentile of the real training clips of that category. That leaves 3,217 of 5,600 clips, added to train only. Val and eval stay real FSD50K clips. **The AudioLDM2 weights are under a non-commercial license (CC BY-NC-SA 4.0). Check it before you release the generated clips or a model trained on them.**

```bash
# 0. The VP caches and crops (see "Visual prompt") and the audio cache (see "Audio prompt")
# 1. Log-mel for the audio cache (one GPU, 4.8GB)
python tools/precompute_mel.py --ap-cache /data2/kato/dataset/ap_cache_fsd50k
# 2. Generated training clips: generate (~40 min on one GPU), keep those mn10 recognizes, build a cache with them
python tools/gen_audio.py --stage gen
python tools/gen_audio.py --stage filter
python tools/gen_audio.py --stage cache --out /data2/kato/dataset/ap_cache_fsd50k_gen
# 3. Image prompt (20 epochs, ~13 min per epoch on one RTX 4090)
python tools/train_omni.py --image-only --img-stem conv --ref-size 224 \
    --base-ckpt ./result/ckpts_minipilot/best_model.pth \
    --out ./result/ckpts_omni_img --epochs 20 --epoch-steps 2000 --batch-size 128 --lr 3e-4 \
    --presence-weight 0.5 --align-weight 1.0 --distill-weight 1.0
# 4. Audio prompt (10 epochs, ~9 min per epoch)
python tools/train_omni.py --audio-only --img-stem conv --ref-size 224 \
    --base-ckpt ./result/ckpts_minipilot/best_model.pth --ap-cache /data2/kato/dataset/ap_cache_fsd50k_gen \
    --out ./result/ckpts_omni_aud --epochs 10 --epoch-steps 2000 --batch-size 128 --lr 3e-4 \
    --presence-weight 0.5 --align-weight 1.0 --distill-weight 1.0
# 5. Evaluate both in one model (image: VP val targets, audio: FSD50K val and eval clips)
python tools/train_omni.py --img-stem conv --ref-size 224 \
    --base-ckpt ./result/ckpts_minipilot/best_model.pth --ap-cache /data2/kato/dataset/ap_cache_fsd50k_gen \
    --out ./result/ckpts_omni_aud --eval-only \
    --resume-image ./result/ckpts_omni_img/best_image.pth --resume-audio ./result/ckpts_omni_aud/best_audio.pth
# Heatmaps next to the text / VP / AP models
python tools/vis_omni.py --omni-ckpt ./result/ckpts_omni_img/best_image.pth \
    --omni-audio-ckpt ./result/ckpts_omni_aud/best_audio.pth --out ./analysis/omni/heatmap_airplane.png
```

What was tried, run by run, is in [docs/omni_prompt_pilot.md](docs/omni_prompt_pilot.md). Starting from raw 16×16 patches at 112px, each of the following helped the image prompt: 20 instead of 10 epochs (+2.0–2.6pt PA), the convolutional stem (+1.6–2.0pt) and the 224px crop (+0.4–1.1pt). LoRA on the MiniLM attention did not help (+0.1–0.3pt, train loss unchanged). A separate GCA per modality (`--img-gca`, `--aud-gca`) gave +1.8–2.7pt PA for the image prompt. For audio it overfit after one epoch and left the clip-level PA 2.9pt lower. The shared GCA is kept, so the three prompt types go through the same GCA and head. The results are in [Result → Omni prompt](#omni-prompt-experimental).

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
| `--presence-index` | — | presence index (`tools/build_presence_index.py`); adds the presence loss |
| `--presence-weight` | `0.5` | weight w of the presence BCE |
| `--presence-batch` | `64` | presence pairs per micro-batch |
| `--presence-neg-frac` / `--presence-expr-frac` | `2/3` / `0.5` | fraction of absent pairs / fraction of absent pairs that are expressions |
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
python test.py --config configs/config.yaml --ckpt ./result/ckpts_minipilot/best_model.pth

# Specify a split
python test.py --config configs/config.yaml --ckpt ./result/ckpts_minipilot/best_model.pth --split val

# Switch datasets
python test.py --config configs/config.yaml --ckpt ./result/ckpts_minipilot/best_model.pth --dataset refcoco+
python test.py --config configs/config.yaml --ckpt ./result/ckpts_minipilot/best_model.pth --dataset vg
python test.py --config configs/config.yaml --ckpt ./result/ckpts_minipilot/best_model.pth --dataset gqa

# Limit the number of samples for a quick check
python test.py --config configs/config.yaml --ckpt ./result/ckpts_minipilot/best_model.pth --max-samples 500

# Skip the comparison with SteerViT (TinySteerViT only)
python test.py --config configs/config.yaml --ckpt ./result/ckpts_minipilot/best_model.pth --no-steervit
```

---

## File structure

```
MiniPilot/
  configs/                # default settings for all parameters and paths (config.yaml / config_tiny.yaml / config_distill.yaml)
  model.py                # GatedCrossAttn / TinyViTBackbone / EfficientFormerV2Backbone
                          # FastViTBackbone / MobileViTXXSBackbone / TinySteerViT
                          # VisualPromptPilot / AudioPromptPilot / OmniPromptPilot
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
    precompute_vp.py      # visual-prompt reference / target caches (COCO / LVIS / Mapillary)
    build_vp_crops.py     # visual-prompt reference crops (--ref-mode crop / crop_sq)
    train_vp.py           # visual-prompt MiniPilot training / evaluation
    vis_vp.py             # visual-prompt sample heatmaps
    audio_class_map.json  # FSD50K label → COCO / LVIS category for the audio prompt
    precompute_audio.py   # audio-prompt clip / target index and mn10 token cache (FSD50K)
    train_ap.py           # audio-prompt MiniPilot training / evaluation
    vis_ap.py             # audio-prompt sample heatmaps (spectrogram / audio / text)
    precompute_mel.py     # log-mel cache for the omni audio prompt
    gen_audio.py          # AudioLDM2 training clips for the omni audio prompt (generate / filter / cache)
    train_omni.py         # omni-prompt MiniPilot training / evaluation (image crop / log-mel into MiniLM)
    vis_omni.py           # omni-prompt heatmaps next to the text / VP / AP models
    vis_omni_gca.py       # omni image prompt with the shared vs. a separate GCA
    vis_loss_diagram.py   # figures of the omni losses (docs/images/omni_losses)
    vis_teacher_inputs.py # inputs and teachers of MiniPilot / omni (docs/images/omni_losses)
    build_presence_index.py # presence index: present / absent names per train image, absent expressions, val pairs
    vg_neg_check.py       # error rate of the VG absent names (checked against VG images that are also in COCO)
    eval_presence.py      # presence AUROC / accuracy (presence val + RefCOCO val), also for SteerViT
    vis_presence.py       # heatmaps for present / absent prompts (assets/presence_examples.png)
    eval_by_type.py       # PA / AHP by expression type (spatial, color, short, long, …) vs SteerViT
    plot_model_size.py    # assets/model_size_comparison.png (size / FLOPs / mean PA vs SteerViT)
  docs/
    ablation.md           # intermediate models, pilots, options that did not help, analysis index
    omni_prompt_pilot.md  # omni prompt: training method, losses and every run
  analysis/               # per-analysis results (GCA layers / heads, expression types, GQA, temperature)
  requirements.txt        # requirements
  train.sh                # training (bash train.sh minipilot [dataset])
  test.sh                 # evaluation on all datasets (bash test.sh <ckpt_path>)
```
