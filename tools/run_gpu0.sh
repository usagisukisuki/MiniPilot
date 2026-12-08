#!/bin/bash
# GPU 0 だけを使って tinysteer 環境の python を実行する
# 使い方: bash tools/run_gpu0.sh <script.py> [args...]
export CUDA_VISIBLE_DEVICES=0
exec /home/kato/anaconda3/envs/tinysteer/bin/python "$@"
