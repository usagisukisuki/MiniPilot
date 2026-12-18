#!/bin/bash
# MiniPilot (steervit distill, GCA 6-11, 8 heads, MLP connector, mask) + presence (写っていない組も学習)
# ベース (result/ckpts_minipilot_steervit_distill_gcafix_deep6_h8_mlp_mask) と同じ設定に --presence-* を足したもの
# 使い方: bash tools/train_presence.sh            (GPU 0)
#         bash tools/train_presence.sh --resume ./result/ckpts_minipilot_presence/last.pth
set -euo pipefail
cd /data2/kato/MiniPilot
OUT=./result/ckpts_minipilot_presence
mkdir -p "$OUT/logs"
export CUDA_VISIBLE_DEVICES=0
/home/kato/anaconda3/envs/tinysteer/bin/python -u train.py \
  --config ./configs/config.yaml \
  --vision-encoder dinov3_vits \
  --text-encoder minilm-l6 \
  --teacher steervit \
  --steervit-ckpt "./pretrained_weights/steervit_dinov2_base (1).pth" \
  --dataset steervit \
  --epochs 15 \
  --batch-size 256 \
  --grad-accum 2 \
  --num-workers 4 \
  --img-cache /data2/kato/dataset/img_cache_224 \
  --gca-blocks 6-11 \
  --gca-heads 8 \
  --connector mlp \
  --teacher-cache /data2/kato/dataset/teacher_cache_steervit \
  --mask-cache /data2/kato/dataset/mask_cache_steervit \
  --mask-eps 0.1 \
  --presence-index ./result/presence_index \
  --presence-weight 0.5 \
  --presence-batch 64 \
  --out "$OUT" \
  "$@" \
  2>&1 | tee -a "$OUT/logs/train_output.log"
