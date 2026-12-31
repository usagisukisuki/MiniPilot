
<p align="center">
  <img src="assets/minipilot_logo.svg" alt="MiniPilot logo" width="600">
</p>

MiniPilot points at what you ask for in an image. It is a small model distilled from [SteerViT](https://arxiv.org/abs/2604.02327): give it a text, a box in another image or a sound, and it returns a heatmap and whether the object is there at all.

<p align="center">
  <img src="assets/model_size_comparison.png" alt="Model size comparison" width="100%">
</p>
<p align="center">
  <img src="assets/heatmap_examples.png" alt="DINOv3 attention without a prompt and MiniPilot-Omni heatmaps for a text, visual and audio prompt" width="100%">
</p>

- **Smaller**: 10.7% of SteerViT's parameters and 7.9% of its FLOPs. Only 5.6M parameters are trained.
- **Accurate localization**: higher mean PA and AHP than SteerViT. SteerViT is still ahead on conditional retrieval (CORE) and on MVTec AD.
- **Multimodal**: MiniPilot-Omni takes a text, a box in another image or a sound clip in one model.
- **Trains on one consumer GPU**: a single RTX 4090 (24GB).

## Model

| Model | Prompt | Params | Trained params | FLOPs |
|---|---|---:|---:|---:|
| **MiniPilot** | text | 49.9M | 5.6M | 10.7G |
| **MiniPilot-Omni** | text, box in another image, or sound clip | 66.2M | +16.3M | text 10.7G, image 17.7G, sound (10 s) 19.5G |

Both use a frozen DINOv3 ViT-S/16 and MiniLM-L6. MiniPilot-Omni adds image and sound inputs to MiniLM-L6 on top of the frozen MiniPilot, so its text results are exactly those of MiniPilot. How it works is in [docs/prompts.md](docs/prompts.md).

## Result

PA is the share of samples where the heatmap peak falls inside the ground-truth box, AHP the share of the heatmap inside it. All results, metrics and conditions are in [docs/results.md](docs/results.md).

### Text prompt (MiniPilot and MiniPilot-Omni)

| PA (%) | RefCOCO val | RefCOCO+ val | RefCOCOg val | VG val | GQA val | Mean of 9 sets | Present or absent (accuracy) | Params | FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SteerViT | 87.9 | 80.4 | 84.2 | 71.1 | 53.0 | 79.1 | 74.4 | 464.4M | 135.8G |
| **MiniPilot** | **91.3** | **80.9** | **85.0** | **73.1** | **59.0** | **81.3** | **95.4** | **49.9M** | **10.7G** |

### Benchmarks of the SteerViT paper

Zero-shot, both models measured with the same scripts. CORE retrieves the image that contains the named object, MOSAIC checks whether the attention moves to the named object, and MVTec AD / VisA segment defects from a text.

| Model | Input | FLOPs | CORE, top-1 | MOSAIC, PR-AUC | MVTec AD, PRO | VisA, PRO |
|---|---:|---:|---:|---:|---:|---:|
| SteerViT | 336 | 135.8G | **96.4** | 49.0 | **82.2** | 76.7 |
| **MiniPilot** | 224 | 10.7G | 87.7 | 56.7 | 78.0 | 74.8 |
| **MiniPilot** | 448 | 48.5G | 94.5 | **68.3** | 79.2 | **76.8** |

### Visual prompt (MiniPilot-Omni)

Box anything in one image and find it in another. The first three columns look for objects of the same category; "anything" is the mean of 10 tasks (objects, parts, colors, materials, patterns, states, the same instance, ...). Defects are image AUROC against other defect types, without training on defects.

| Prompt | COCO PA | LVIS PA | Mapillary PA | Anything, PA | Defects, MVTec AD | Defects, VisA |
|---|---:|---:|---:|---:|---:|---:|
| Text (category name) | **86.6** | **81.9** | 53.9 | — | — | — |
| **Visual prompt** | 77.4 | 72.3 | **64.7** | 62.2 | 67.4 | 64.1 |

### Audio prompt (MiniPilot-Omni)

Find the object that makes the sound (FSD50K eval clips, 28 categories). "Present or absent" tells whether such an object is in the image.

| Prompt | PA | AHP | PA (category mean) | AHP (category mean) | Present or absent (AUROC) | Present or absent (accuracy) |
|---|---:|---:|---:|---:|---:|---:|
| Text (category name) | **91.1** | **83.8** | **80.6** | **69.8** | **99.4** | **95.9** |
| **Audio prompt** | 80.4 | 78.1 | 68.1 | 65.6 | 87.2 | 79.0 |

## Getting started

```bash
conda activate tinysteer
pip install -r requirements.txt

# Evaluate a checkpoint on RefCOCO/+/g, VG and GQA
bash test.sh ./result/ckpts_minipilot/best_model.pth

# Baseline training. The MiniPilot recipe also needs caches: see docs/training.md
CUDA_VISIBLE_DEVICES=0 IMG_CACHE=/data2/kato/dataset/img_cache_224 bash train.sh minipilot steervit

# MiniPilot-Omni, on top of a trained MiniPilot: train the visual prompt, then add the audio weights (see docs/prompts.md)
bash tools/run_image_prompt.sh my_run
bash tools/run_gpu0.sh tools/merge_omni.py --image result/ckpts_ip_my_run/best_model.pth --out result/ckpts_omni_my_run/best_model.pth
```

## Documentation

| Page | Content |
|---|---|
| [docs/results.md](docs/results.md) | every result table, metrics and evaluation conditions |
| [docs/training.md](docs/training.md) | training MiniPilot: recipe, datasets, architecture, encoders, teachers, caches |
| [docs/prompts.md](docs/prompts.md) | MiniPilot-Omni: how the visual and audio prompts work and how to train them |
| [docs/reference.md](docs/reference.md) | all options, output files, visualization, evaluation, file structure |
| [docs/ablation.md](docs/ablation.md) | how MiniPilot was built step by step, and what did not help |
| [docs/image_prompt.md](docs/image_prompt.md) | visual prompt: results, alternatives tried, Python example (Japanese) |
| [docs/omni_prompt_pilot.md](docs/omni_prompt_pilot.md) | MiniPilot-Omni: every run of the first version (Japanese) |

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). Pretrained weights, datasets and other third-party components (DINOv3, MiniLM, SteerViT, EfficientAT, AudioLDM2, ...) keep their own licenses. In particular, the AudioLDM2 weights used to generate extra audio clips are non-commercial (see [docs/prompts.md](docs/prompts.md#omni-prompt-toolstrain_omnipy-experimental)).
