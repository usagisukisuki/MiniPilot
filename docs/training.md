# Training MiniPilot: details

The commands for the released recipe are in [Training MiniPilot](#training-minipilot). All options are listed in [reference.md](reference.md).

## Environment

```bash
conda activate tinysteer
pip install -r requirements.txt
```

Required packages: `torch`, `torchvision`, `timm >= 1.0`, `transformers`, `pycocotools`, `tqdm`, `matplotlib`, `numpy`, `Pillow`, `pyyaml`, and `steervit` (installed from GitHub by `requirements.txt`; needed for `--teacher steervit/both` and for the SteerViT comparison in `test.py`).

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

With the caches, the SteerViT checkpoint is used only for the val loss (computed against the unsharpened SteerViT heatmap) and the visualizations. Val loss is not comparable across teachers; compare runs with `test.sh`. Options that were tried and did not help (`--vg-per-epoch`, `--augment`, `--warmup-epochs`) are listed in [docs/ablation.md](ablation.md#training-options-that-did-not-help).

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

Use `steervit` with `--mask-cache` (the MiniPilot recipe). In pilots, `steervit` beat `bbox` by +1.3–4.3pt PA, and adding `--mask-cache` raised PA on all 9 sets and AHP by +6.8–9.4pt on RefCOCO; details in [docs/ablation.md](ablation.md#teacher-pilots).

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
