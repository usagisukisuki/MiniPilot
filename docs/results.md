# Results

MiniPilot-Omni is MiniPilot plus the **Visual prompt** and the audio side of the **Omni prompt** below, in one checkpoint. The other prompt models in the tables are earlier versions, kept for comparison.

Results of the referring localization evaluation (`test.sh`, best-val-loss checkpoint). Values are in %; bold marks the best value in each column. The intermediate models, pilots and analyses behind MiniPilot are in [docs/ablation.md](ablation.md).

- **MiniPilot**: DINOv3 ViT-S/16 + MiniLM-L6 (both frozen), GCA in blocks 6–11 with 8 heads, MLP connector, distilled from the SteerViT heatmap sharpened by the object mask, plus the presence loss on image–text pairs whose object is absent (see [Training MiniPilot](training.md#training-minipilot)). Trained on `--dataset steervit` (RefCOCO/+/g, VG, LVIS, Mapillary; no GQA) for 15 epochs, best val loss at epoch 13. The model without the presence loss is in [docs/ablation.md](ablation.md); the presence loss raises PA on 6 of 9 sets (+0.2–0.9pt; −0.2 / −0.6 / −0.2pt on RefCOCO testB, RefCOCO+ testB and RefCOCOg) and AHP on all of them except RefCOCO+ testB (unchanged). The visual / audio prompt models below are built on this MiniPilot checkpoint and also trained with the presence loss.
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
| **MiniPilot + visual prompt** | DINOv3 ViT-S/16 / MiniLM-L6 (224px crop) | 58.3M (12.5%) | 8.33M | 17.72G (13.1%) | — |
| **MiniPilot + audio prompt** | DINOv3 ViT-S/16 / EfficientAT mn10_as (10 s clip) | 31.1M (6.7%) | 6.51M | 11.59G (8.5%) | — |

The visual prompt row counts the text path too (the same model takes both prompts) and leaves out the unused audio parts. 6.0G of its FLOPs encode the reference, once per reference.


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
  <img src="../assets/presence_examples.png" alt="Heatmaps for a present name, an absent name and an absent expression: SteerViT, MiniPilot without the presence loss and MiniPilot" width="100%">
</p>

Columns: SteerViT, MiniPilot without the presence loss and MiniPilot, each with a category name that is in the image, one that is not, and an expression for a category that is not. The opacity of each heatmap is σ(s) and the title shows p = σ(s), green when correct (p > 0.5 for a present prompt, ≤ 0.5 otherwise). SteerViT's σ(s) is low even for objects in the image (its best threshold is s > −2.14), so its heatmaps are faint. Made with `tools/vis_presence.py`.


### CORE (conditional image retrieval)

The main benchmark of the SteerViT paper: given an image and a text naming an object in it, retrieve another image of the same scene that contains the object, using only the global feature (CLS of the last block). Top-1 accuracy (%) over the 2,390 public images, with 95% intervals; "wrong text" names one of the other four objects of the scene. Made with `tools/eval_core.py`, which follows the official `core_eval.py`.

| Model | Input | FLOPs | No text (original ViT) | Correct text | Wrong text | Correct text vs SteerViT |
|---|---:|---:|---:|---:|---:|---:|
| SteerViT (original) | 336 | 135.8G | 43.7 | **96.4** [95.6, 97.2] | 53.5 | — |
| **MiniPilot** | 224 | 10.7G | 41.3 | 87.7 [86.3, 89.2] | 36.5 | −8.7 [−10.1, −7.4] |
| **MiniPilot** | 336 | 24.7G | 45.2 | 93.7 [92.6, 94.7] | 37.7 | −2.7 [−3.6, −1.8] |
| **MiniPilot** | 448 | 48.5G | 46.5 | 94.5 [93.5, 95.4] | 38.1 | −2.0 [−2.9, −1.1] |

SteerViT reproduces the paper (96.0; DINOv2 43.7). MiniPilot was trained at 224px only and its loss never touches CLS, but the text still steers it. It loses to SteerViT at every input size. At 224px the misses are mostly small objects (trash can 54%, birdhouse 63%, TV remote 67%), and most of the gap closes with a larger input.

### MOSAIC (does the attention follow the text?)

Four images are stitched into a 2×2 mosaic, the text is the name of a class in it, and the CLS attention of the last block (mean over heads) is compared with the mask of that class: PR-AUC, mean over (mosaic, class) pairs. The mosaics of the paper are not public. These are rebuilt from the 1,449 VOC2012 segmentation val images (363 mosaics as in the paper, 1,825 pairs, random grouping). "Patch" uses the patch grid of each model as in the paper; "pixel" compares at 448×448, so it is the fair column between models with different grids. Made with `tools/eval_mosaic.py`.

| Model | Input | No text, pixel | "person", patch | "person", pixel | "the person", pixel | Output heatmap, "person", pixel |
|---|---:|---:|---:|---:|---:|---:|
| SteerViT (original) | 336 | 15.7 | 49.0 | 49.0 | 56.0 | 62.3 |
| **MiniPilot** | 224 | 19.6 | 65.4 | 56.7 | 57.3 | 65.6 |
| **MiniPilot** | 336 | 20.0 | 66.4 | 64.0 | 64.8 | 74.3 |
| **MiniPilot** | 448 | **20.4** | **68.9** | **68.3** | **69.4** | **78.8** |

SteerViT is close to the paper (50.2; DINOv2 14.3, here 15.8 on patches). With "the" before the class name SteerViT gains 7pt, and at 224px the two models are nearly level (57.3 vs 56.0).

### Anomaly segmentation from a text (MVTec AD, VisA)

No training on defects. The anomaly map is the output heatmap, averaged over ten prompts such as "the anomaly in the <object>."; pixel AUROC / PRO / F1max at 512×512, mean over the categories (15 / 12). The paper publishes only the first prompt, so the other nine are ours. Made with `tools/eval_anomaly.py` and `tools/eval_visa_text.py`.

| Model | Input | MVTec AUROC | MVTec PRO | MVTec F1max | VisA AUROC | VisA PRO | VisA F1max |
|---|---:|---:|---:|---:|---:|---:|---:|
| SteerViT (paper) | 336 | 87.8 | 82.1 | 35.6 | 92.1 | 82.0 | 18.3 |
| SteerViT (measured here) | 336 | **89.6** | **82.2** | **36.4** | **91.3** | 76.7 | **16.4** |
| **MiniPilot** | 224 | 87.0 | 78.0 | 30.3 | 89.2 | 74.8 | 13.7 |
| **MiniPilot** | 448 | 85.8 | 79.2 | 32.6 | 89.6 | **76.8** | 15.6 |

- With few categories the intervals are wide. PRO against SteerViT: MVTec −4.1 [−7.8, −0.6] at 224px and −2.9 [−8.5, +1.6] at 448px; VisA −1.9 [−9.8, +7.1] and +0.0 [−8.8, +9.6].
- On VisA our SteerViT is 5pt below the paper (candle 53.7, printed circuit boards 62.8–75.5). The prompts and object names of the paper are not published, so the cause is not known; against the paper's number MiniPilot is behind.

### Visual prompt

The model is `OmniMatchPilot` ([Visual prompt](prompts.md#visual-prompt-image_promptpy)); the reference image goes through MiniLM only.

**Objects of the same category** (`tools/eval_ip_category.py`): one fixed reference per target, taken from a different image.

| Prompt | COCO PA | COCO AHP | LVIS PA | LVIS AHP | Mapillary PA | Mapillary AHP |
|---|---:|---:|---:|---:|---:|---:|
| MiniPilot, text prompt (category name) | **86.6** | **76.7** | **81.9** | **69.2** | 53.9 | 53.7 |
| **MiniPilot + visual prompt** | 77.4 | 71.6 | 72.3 | 67.0 | **64.7** | **64.8** |

Presence on the same val targets, each paired with one fixed reference (or category name) of a category that is not in the target image (the negatives of `tools/build_vp_neg.py`). Accuracy is the fraction of present / absent pairs classified correctly with s > 0.

| Prompt | COCO AUROC | COCO accuracy | LVIS AUROC | LVIS accuracy | Mapillary AUROC | Mapillary accuracy |
|---|---:|---:|---:|---:|---:|---:|
| MiniPilot, text prompt (category name) | **98.8** | **94.5** | **96.3** | **87.3** | 84.3 | 70.9 |
| **MiniPilot + visual prompt** | 91.8 | 83.2 | 92.2 | 80.9 | **89.8** | **76.3** |

The visual prompt model is not trained on the COCO category boxes. It is compared with the earlier image-prompt models, which are, in [Omni prompt](#omni-prompt-experimental).

**Anything in the box** (PA, `tools/train_image_prompt.py --eval-only`): the reference and the target share a category (LVIS, Mapillary), a Visual Genome description (object to distractor) or are two views of the same instance. "Distractor" is a color question with an object of the same name and another color in the image.

| Prompt | LVIS | Mapillary | Object | Part | Color | Material | Pattern | State | Distractor | Same instance | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| omni, image crop | 63.7 | 66.8 | 36.7 | 23.0 | 41.0 | 38.7 | 51.5 | 36.3 | 34.5 | 46.8 | 43.9 |
| **MiniPilot + visual prompt** | **70.2** | **72.3** | **50.1** | **46.7** | **59.8** | **55.2** | **68.9** | **56.4** | **56.3** | **86.0** | **62.2** |

**Defects** (image AUROC, 448px target, one defect image + box as the reference, no training on defects): "other defects" separates defects of the reference's type from other types, "normal" separates them from normal images.

| Prompt | MVTec AD, other defects | MVTec AD, normal | VisA, other defects | VisA, normal |
|---|---:|---:|---:|---:|
| omni, image crop | 57.2 | **76.5** | 54.7 | 58.2 |
| **MiniPilot + visual prompt** | **67.4** | **76.5** | **64.1** | **69.5** |

The omni row on MVTec AD uses a 224px target. MVTec AD was looked at many times during development, VisA only at the end. The scores are still low for practical use, above all for small defects. Everything that was tried is in [docs/image_prompt.md](image_prompt.md).


### Audio prompt (FSD50K clip)

| Prompt | PA | AHP | PA (category mean) | AHP (category mean) | Presence AUROC | Presence accuracy |
|---|---:|---:|---:|---:|---:|---:|
| MiniPilot, text prompt (category name) | **91.1** | **83.8** | **80.6** | 69.8 | **99.4** | **95.9** |
| **audio, mn10 tokens + random token spans** (`--crop-min 0.3`) | 84.2 | 81.0 | 74.4 | **70.4** | 93.2 | 84.4 |

Eval clips (FSD50K eval), presence negatives as in the visual prompt (a clip of a category that is not in the image). `best_model.pth` is chosen by val L_heat + 0.5 · BCE, which was lowest after epoch 1; later epochs reach AHP 84–85 and presence AUROC ~95 on the val clips while the val loss rises. Without the presence loss (best at epoch 2), the audio prompt model reached PA 84.1, AHP 83.5, category-mean PA 73.5 and AHP 73.1.

### Omni prompt (experimental)

The image prompt is evaluated on the visual-prompt val targets and the audio prompt on the FSD50K eval clips, with the same targets and presence negatives as above. Both checkpoints are loaded into one model (`--eval-only --resume-image … --resume-audio …`); the GCA and seg head are MiniPilot's text ones for all rows marked "omni". The current [visual prompt](#visual-prompt) model and the earlier `VisualPromptPilot` (a separate GCA and seg head, reference through DINOv3) are listed for comparison. VisualPromptPilot and omni are trained on COCO + LVIS + Mapillary, the current visual prompt model on LVIS + Mapillary + Visual Genome.

| Prompt | COCO PA | COCO AHP | LVIS PA | LVIS AHP | Mapillary PA | Mapillary AHP |
|---|---:|---:|---:|---:|---:|---:|
| MiniPilot, text prompt (category name) | **86.6** | 76.7 | **81.9** | 69.2 | 53.9 | 53.7 |
| VisualPromptPilot (reference in DINOv3, 112px crop) | 83.3 | **79.9** | 75.2 | **71.9** | **67.1** | **68.5** |
| omni, image crop in MiniLM (224px, conv stem) | 78.0 | 73.8 | 66.9 | 63.0 | 63.8 | 64.5 |
| visual prompt (omni + matching, 224px crop) | 77.4 | 71.6 | 72.3 | 67.0 | 64.7 | 64.8 |

| Prompt | COCO AUROC | COCO accuracy | LVIS AUROC | LVIS accuracy | Mapillary AUROC | Mapillary accuracy |
|---|---:|---:|---:|---:|---:|---:|
| MiniPilot, text prompt (category name) | **98.8** | **94.5** | **96.3** | **87.3** | 84.3 | 70.9 |
| VisualPromptPilot (reference in DINOv3, 112px crop) | 97.0 | 90.0 | 94.0 | 85.0 | **92.1** | **81.4** |
| omni, image crop in MiniLM (224px, conv stem) | 94.0 | 85.0 | 88.8 | 78.5 | 88.6 | 76.8 |
| visual prompt (omni + matching, 224px crop) | 91.8 | 83.2 | 92.2 | 80.9 | 89.8 | 76.3 |

| Prompt | PA | AHP | PA (category mean) | AHP (category mean) | Presence AUROC | Presence accuracy |
|---|---:|---:|---:|---:|---:|---:|
| MiniPilot, text prompt (category name) | **91.1** | **83.8** | **80.6** | 69.8 | **99.4** | **95.9** |
| audio prompt (mn10 tokens) | 84.2 | 81.0 | 74.4 | **70.4** | 93.2 | 84.4 |
| omni, log-mel in MiniLM | 80.4 | 78.1 | 68.1 | 65.6 | 87.2 | 79.0 |

The image checkpoint is from epoch 20 of 20 (the val loss was still falling). The audio checkpoint is from epoch 2 of 10: the val loss rises after that even with the generated clips. It was trained with the 16×16 patch stem at 112px, which the audio path does not use; the evaluation skips the image-stem weights of the audio checkpoint when their shapes differ. A second audio run with the conv stem settings (which only changes the random initialization of the audio path) also stopped at epoch 2 and reached PA 78.1, AHP 77.0, category-mean PA 65.9 and AHP 64.6, presence AUROC 85.9, so the audio numbers vary by about 2pt between runs.

### Figure at the top of the README

The same prompt ("airplane", a reference box, an airplane sound) is put on two images with an airplane and two without (a train, a cat). The first column is the attention of DINOv3 without a prompt. The prompt columns are MiniPilot-Omni and show (z − median of the image)⁺ · σ(s) on one color scale: the shape of the heatmap, scaled by the probability that the object is present. With the presence loss, the logits of an image that contains the object are raised as a whole, background included, so the raw logits would color the background too. Made with `tools/vis_teaser.py --prompt 4192`; `--map attention` draws attention maps in all columns instead.
