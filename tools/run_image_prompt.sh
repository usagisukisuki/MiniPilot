#!/bin/bash
# 画像プロンプト (docs/image_prompt.md) の学習と評価: 蒸留だけの事前学習 → 物探しの学習 → MVTec / VisA → 図。GPU 0 だけを使う
# 本番の学習は 1,000 回ごとに途中経過を保存する。止まったら、もう一度実行すると続きから始まる (事前学習は済んでいれば飛ばす)
# IMG は縮小画像 (img_cache_224 / img_cache_512) のある場所。HDD だと遅いので、tools/copy_img_cache.py で SSD に写して使う
# 使い方: systemd-run --user --scope bash tools/run_image_prompt.sh <名前>   → result/ckpts_ip_<名前>
set -e
cd "$(dirname "$0")/.."
N=${1:?名前を付けてください}
IMG=${IMG:-/home/kato/minipilot_img_cache}
PRE=./result/ckpts_ip_distill
OUT=./result/ckpts_ip_$N

for d in img_cache_224 img_cache_512; do
  if [ ! -d "$IMG/$d" ]; then
    echo "$IMG/$d がありません。先に写してください (合計 71GB): python tools/copy_img_cache.py /data2/kato/dataset/$d $IMG/$d"
    exit 1
  fi
done

if [ ! -e $PRE/best_model.pth ]; then
  bash tools/run_gpu0.sh tools/pretrain_ip_distill.py --img-root $IMG --out $PRE.tmp
  mv $PRE.tmp $PRE
fi
if [ -e $OUT/best_model.pth ] && [ ! -e $OUT/last.pth ]; then
  echo "$OUT は学習済みです。評価だけします"
else
  bash tools/run_gpu0.sh tools/train_image_prompt.py --resume $PRE/best_model.pth --save-every 1000 --img-root $IMG --out $OUT
fi
bash tools/run_gpu0.sh tools/eval_anomaly_ip.py $OUT --out ./result/anomaly_mvtec/ip_$N | tee result/anomaly_ip_$N.log
bash tools/run_gpu0.sh tools/eval_visa_ip.py $OUT --out ./result/anomaly_visa/ip_$N | tee result/anomaly_visa/ip_$N.log
bash tools/run_gpu0.sh tools/vis_image_prompt.py $N
