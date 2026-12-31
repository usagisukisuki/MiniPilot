# Reference: options, outputs, evaluation and files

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

## Evaluation

Referring localization: Pointing Accuracy is measured on RefCOCO / RefCOCO+ / RefCOCOg / Visual Genome / GQA with `test.py`. CORE, the conditional retrieval benchmark of the SteerViT paper (arXiv:2604.02327), is a different evaluation: `tools/eval_core.py` ([results](results.md#core-conditional-image-retrieval)).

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
  image_prompt.py         # OmniMatchPilot (visual prompt)
  dataset.py              # RefCOCOLocalDataset / COCODetDataset / VGRegionDataset / GQASceneGraphDataset / DAMDataset
                          # DATASET_PRESETS / build_loaders / image cache
                          # TeacherRowIndex / _TeacherRowWrapper (teacher-cache rows)
                          # _CappedConcatSampler (--vg-per-epoch) / _AugmentWrapper (--augment)
  train.py                # training script
  test.py                 # referring localization evaluation (PA / AHP)
  tools/
    build_img_cache.py    # resized image cache (--img-cache)
    precompute_teacher.py # SteerViT teacher cache (--teacher-cache)
    precompute_mask.py    # object-mask coverage cache (--mask-cache)
    precompute_vp.py      # visual-prompt reference / target caches (COCO / LVIS / Mapillary)
    build_vp_crops.py     # visual-prompt reference crops (--ref-mode crop / crop_sq)
    run_image_prompt.sh   # visual prompt: both training steps, then evaluation
    build_vg_groups.py    # Visual Genome regions with the same description (visual-prompt training)
    copy_img_cache.py     # copy an image cache to an SSD
    pretrain_ip_distill.py # visual prompt, step 1: distillation only
    train_image_prompt.py # visual prompt, step 2: retrieval training / 10-task evaluation
    eval_ip_category.py   # visual prompt on the same-category val targets, next to the omni prompt
    eval_anomaly_ip.py    # visual prompt on MVTec AD defects
    eval_visa_ip.py       # visual prompt on VisA defects
    vis_image_prompt.py   # visual-prompt sample heatmaps
    train_vp.py           # VisualPromptPilot (earlier visual prompt) training / evaluation
    vis_vp.py             # VisualPromptPilot sample heatmaps
    audio_class_map.json  # FSD50K label → COCO / LVIS category for the audio prompt
    precompute_audio.py   # audio-prompt clip / target index and mn10 token cache (FSD50K)
    train_ap.py           # audio-prompt MiniPilot training / evaluation
    vis_ap.py             # audio-prompt sample heatmaps (spectrogram / audio / text)
    precompute_mel.py     # log-mel cache for the omni audio prompt
    gen_audio.py          # AudioLDM2 training clips for the omni audio prompt (generate / filter / cache)
    train_omni.py         # omni-prompt MiniPilot training / evaluation (image crop / log-mel into MiniLM)
    merge_omni.py         # MiniPilot-Omni: put the image and audio weights into one checkpoint
    vis_omni.py           # omni-prompt heatmaps next to the text / VP / AP models
    vis_omni_gca.py       # omni image prompt with the shared vs. a separate GCA
    vis_loss_diagram.py   # figures of the omni losses (docs/images/omni_losses)
    vis_teacher_inputs.py # inputs and teachers of MiniPilot / omni (docs/images/omni_losses)
    build_presence_index.py # presence index: present / absent names per train image, absent expressions, val pairs
    vg_neg_check.py       # error rate of the VG absent names (checked against VG images that are also in COCO)
    eval_core.py          # CORE: conditional image retrieval, MiniPilot and SteerViT
    eval_mosaic.py        # MOSAIC: attention vs the mask of the named class (rebuilt from VOC2012)
    eval_visa_text.py     # VisA anomaly segmentation from a text, MiniPilot and SteerViT
    eval_presence.py      # presence AUROC / accuracy (presence val + RefCOCO val), also for SteerViT
    vis_presence.py       # heatmaps for present / absent prompts (assets/presence_examples.png)
    eval_by_type.py       # PA / AHP by expression type (spatial, color, short, long, …) vs SteerViT
    plot_model_size.py    # assets/model_size_comparison.png (size / FLOPs / mean PA vs SteerViT)
  docs/
    ablation.md           # intermediate models, pilots, options that did not help, analysis index
    results.md            # every result table
    training.md           # training MiniPilot in detail
    prompts.md            # visual / audio / omni prompts
    reference.md          # this page
    omni_prompt_pilot.md  # omni prompt: training method, losses and every run
    image_prompt.md       # visual prompt: method, results and the alternatives tried
  analysis/               # per-analysis results (GCA layers / heads, expression types, GQA, temperature)
  requirements.txt        # requirements
  train.sh                # training (bash train.sh minipilot [dataset])
  test.sh                 # evaluation on all datasets (bash test.sh <ckpt_path>)
```
