#!/bin/bash
# 学習スクリプト
# configs/config.yaml でデフォルト値を管理。CLI 引数で上書き可能。
# 使い方: bash train.sh <model> [dataset]
#   model  : minipilot | nanopilot | picopilot | femtopilot
#   dataset: all (default) | steervit | ...
# GPU は CUDA_VISIBLE_DEVICES で指定 (例: CUDA_VISIBLE_DEVICES=0 bash train.sh minipilot steervit)
# RESUME=<ckpt> を指定すると続きから再開 (例: RESUME=./result/ckpts_minipilot_steervit/last.pth)
# EXTRA="<追加引数>" で train.py に引数を追加、TAG=<名前> で出力先を ckpts_<model>_<dataset>_<TAG> に分ける
#   例: TAG=vgcap EXTRA="--vg-per-epoch 1000000" bash train.sh minipilot steervit
# IMG_CACHE=<dir> を指定すると tools/build_img_cache.py の縮小画像キャッシュから読む
set -euo pipefail

MODEL=${1:-minipilot}
DATASET=${2:-all}
case "$MODEL" in
  minipilot)  VIS=dinov3_vits;         BS=256; ACC=2 ;;  # 実効 512 (24GB GPU で 512 は OOM)
  nanopilot)  VIS=vit_tiny;            BS=512; ACC=1 ;;
  picopilot)  VIS=efficientformerv2_s0; BS=256; ACC=1 ;;
  femtopilot) VIS=mobilevit_xxs;       BS=256; ACC=1 ;;
  *) echo "unknown model: $MODEL"; exit 1 ;;
esac

if [ "$DATASET" = all ]; then OUT=./result/ckpts_${MODEL}; else OUT=./result/ckpts_${MODEL}_${DATASET}; fi
OUT=${OUT}${TAG:+_$TAG}
mkdir -p "$OUT/logs"

python -u train.py \
  --config ./configs/config.yaml \
  --vision-encoder "$VIS" \
  --text-encoder minilm-l6 \
  --teacher bbox \
  --dataset "$DATASET" \
  --epochs 15 \
  --batch-size "$BS" \
  --grad-accum "$ACC" \
  --num-workers 4 \
  --out "$OUT" \
  ${IMG_CACHE:+--img-cache "$IMG_CACHE"} \
  ${RESUME:+--resume "$RESUME"} \
  ${EXTRA:-} \
  2>&1 | tee ${RESUME:+-a} "$OUT/logs/train_output.log"
