# Visual, audio and omni prompts

How the prompt models on top of the frozen MiniPilot work and how to train them. The scores are in [results.md](results.md).

There are two models:

| Model | Prompt | Trained | Checkpoint |
|---|---|---:|---|
| **MiniPilot** | text | 5.6M | `result/ckpts_minipilot/best_model.pth` |
| **MiniPilot-Omni** | text, box in another image, or sound clip | +16.3M on the frozen MiniPilot | `result/ckpts_minipilot_omni/best_model.pth` |

The image and sound parts of MiniPilot-Omni are trained separately and use separate weights, so `tools/merge_omni.py` puts them into one checkpoint: the image part from [Visual prompt](#visual-prompt-image_promptpy) and the sound part from the audio run of [Omni prompt](#omni-prompt-toolstrain_omnipy-experimental). It checks that the text, image and sound outputs are identical to those of the separate checkpoints; `--eval` also scores the audio prompt.

```bash
bash tools/run_gpu0.sh tools/merge_omni.py --eval
```

```python
from image_prompt import load_image_prompt
model = load_image_prompt("result/ckpts_minipilot_omni/best_model.pth")
model.base(images, texts)                      # text: patch features (then model.base.lin_seg_head), as in MiniPilot
model(images, ref_crops, boxes)                # box in another image: patch logits
model.forward_audio(images, log_mel, lengths)  # sound clip: patch logits
```

`VisualPromptPilot` and `AudioPromptPilot` below are earlier models with their own encoder or GCA for one prompt type, kept for comparison.

MiniPilot also says whether the prompt is in the image at all: σ(log mean exp of the patch logits) is the probability that the object is present (see [Presence](results.md#presence-is-the-object-in-the-image)). This needs no extra parameters.

The visual prompt model finds what is boxed in another image: an object, a part, a color, a material, a pattern, a state or the very same instance. It extends the omni prompt model below: the reference goes through MiniLM-L6 only, and its features are also compared with every patch of the target. Details are in [Visual prompt](#visual-prompt-image_promptpy).

The omni prompt model (experimental) feeds an image crop or a sound into MiniLM-L6 itself and reuses MiniPilot's frozen text connector, GCA and seg head, so all three prompt types go through one GCA. It trains a copy of the MiniLM FFNs and an input stem per modality, with the same presence loss, so it also says whether the object of the reference box or the sound is in the image. Details are in [Omni prompt](#omni-prompt-toolstrain_omnipy-experimental).

## Visual prompt (`image_prompt.py`)

`OmniMatchPilot` (in `image_prompt.py`) prompts MiniPilot with **a box in another image** instead of text and outputs a heatmap over the target for whatever is in the box: an object, a part, a color, a material, a pattern, a state or the same instance. It builds on the [omni prompt](#omni-prompt-toolstrain_omnipy-experimental). MiniPilot stays frozen, and 8.3M parameters are trained on top of it.

```
reference: 2× the box, 224px → conv stem ★ → 14×14 tokens → MiniLM (image FFN ★)
    ├─ tokens inside the box → text connector → keys / values of the text GCA
    └─ distillation head ★ → DINOv3-like features ─┐
target → DINOv3 + GCA → final features ────────────┴→ matching → small MLP ★ → added to the features → text seg head
```

- **Reference**: it goes through MiniLM only. DINOv3 sees the reference only during training, as the distillation teacher.
- **Matching** (`match_maps`, no weights): for each target patch, the similarity to the patches inside the box, the similarity to those outside, and whether it differs from its surroundings in the same way as the inside of the box does.
- **Training data**: LVIS, Mapillary and Visual Genome, which MiniPilot is also trained on. No defect data.
- **Step 1, distillation only** (8,000 steps, ~1 h): random crops without labels; the MiniLM output learns to predict the last DINOv3 layer.
- **Step 2, retrieval** (24,000 steps, ~3 h 20 min): 65% same category, 25% same Visual Genome description, 10% same instance. L = L_heat + 0.5 · L_pres + L_align + L_dist, as in the omni prompt.

```bash
# 0. The VP caches (see "Data" below), the 512px image cache, and the Visual Genome description groups
python tools/build_vg_groups.py --out /data2/kato/dataset/vg_groups
# 1. Copy the image caches to an SSD (71GB; training from an HDD is slow)
python tools/copy_img_cache.py /data2/kato/dataset/img_cache_224 /home/kato/minipilot_img_cache/img_cache_224
python tools/copy_img_cache.py /data2/kato/dataset/img_cache_512 /home/kato/minipilot_img_cache/img_cache_512
# 2. Train both steps, then evaluate on MVTec AD and VisA (→ result/ckpts_ip_my_run). Run it again to resume.
#    The MiniPilot checkpoint is read from ./result/ckpts_minipilot_presence/best_model.pth
bash tools/run_image_prompt.sh my_run
# 3. Objects of the same category, on the val targets below (coco / lvis / mapillary)
python tools/eval_ip_category.py coco --ckpt ./result/ckpts_ip_my_run/best_model.pth
```

A usage example in Python, the full results and the alternatives that were tried are in [docs/image_prompt.md](image_prompt.md) (Japanese).

The targets, references and metrics of the same-category evaluation, also used by the audio and omni prompts:

- **Teacher**: mask coverage (14×14) of all instances of that category in the target, normalized to a distribution (soft CE).
- **Reference**: in training, a random box of the same category from a different image. In val, one fixed box per target (seed 0).
- **Metrics**: PA (the peak patch falls inside a GT box of the category) and AHP (heatmap mass on patches that overlap those boxes).
- **Presence**: as in MiniPilot, L_heat + 0.5 · BCE(σ(s), y) with s = log mean exp of the patch logits. Half of each batch also gets a reference that does not match the target image (y = 0). Absent categories come from `tools/build_vp_neg.py`: COCO categories without any annotation in the image, LVIS `neg_category_ids`, and Mapillary thing classes without a segment.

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
```

### Earlier model: `VisualPromptPilot` (`tools/train_vp.py`)

The first visual prompt model finds objects of the same category only. It has its own GCA (`vp_gca`, blocks 6–11) and seg head, about 5.6M trained parameters. The reference goes through the same frozen DINOv3, and the patch tokens inside the box become the GCA keys and values (`--encoder region`). With `--ref-mode crop`, the reference is the box cut out of the original image (+10% context on each side) at 112px.

```bash
# Train on all three (10 epochs, ~30–40 min per epoch on one RTX 4090 once the crops are in the page cache)
python tools/train_vp.py --encoder region --ref-mode crop --ref-size 112 \
    --base-ckpt ./result/ckpts_minipilot/best_model.pth \
    --vp-cache /data2/kato/dataset/vp_cache_coco,/data2/kato/dataset/vp_cache_lvis,/data2/kato/dataset/vp_cache_mapillary \
    --img-cache /data2/kato/dataset/img_cache_224 --presence-weight 0.5 \
    --out ./result/ckpts_vp_mix_crop112 --epochs 10 --batch-size 256 --lr 3e-4
# Text-prompt baseline on the same val targets (prompt = category name): add --text-baseline
# Evaluate only: add --eval-only --resume <ckpt>. Resume a stopped run: add --resume <out>/last.pth
```

With several caches, `--vp-cache` takes a comma-separated list. Their train sets are concatenated, each val set is evaluated separately, and `best_model.pth` is chosen by the mean of the val losses. On `--resume`, `history.json` keeps the earlier epochs and the optimizer state is restored, if the checkpoint has one.

Its results are in the comparison in [Result → Omni prompt](results.md#omni-prompt-experimental). `tools/vis_vp.py` draws sample heatmaps (see `analysis/vp_crop112/`).

---

## Audio prompt (`tools/train_ap.py`)

`AudioPromptPilot` (in `model.py`) prompts MiniPilot with **a sound clip**: given a clip from FSD50K (a dog barking, a toilet flushing, …), it outputs a heatmap over an image for every object of that category. The pairs are formed by category only, so the task is to recognize what makes the sound and point at it. It has the same shape as `VisualPromptPilot`. Each clip goes through the frozen EfficientAT mn10_as (AudioSet-trained). Its last feature map, averaged over frequency, gives a token sequence of about 3 tokens per second (960-d, first 10 s, at most 32 tokens). A LayerNorm + 2-layer MLP connector turns these into the keys and values of a separate GCA set (blocks 6–11), initialized from the text GCA. MiniPilot stays frozen.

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

The results are in [Result → Audio prompt](results.md#audio-prompt-fsd50k-clip). `analysis/ap/` shows a spectrogram, the audio-prompt heatmap and the text-prompt heatmap for one target per category.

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

What was tried, run by run, is in [docs/omni_prompt_pilot.md](omni_prompt_pilot.md). Starting from raw 16×16 patches at 112px, each of the following helped the image prompt: 20 instead of 10 epochs (+2.0–2.6pt PA), the convolutional stem (+1.6–2.0pt) and the 224px crop (+0.4–1.1pt). LoRA on the MiniLM attention did not help (+0.1–0.3pt, train loss unchanged). A separate GCA per modality (`--img-gca`, `--aud-gca`) gave +1.8–2.7pt PA for the image prompt. For audio it overfit after one epoch and left the clip-level PA 2.9pt lower. The shared GCA is kept, so the three prompt types go through the same GCA and head. The results are in [Result → Omni prompt](results.md#omni-prompt-experimental).
