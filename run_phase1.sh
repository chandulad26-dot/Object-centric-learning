#!/usr/bin/env bash
# Phase 1: STEVE @ 64x64 on MOVi-A. Re-run after a Kaggle session timeout: training resumes from checkpoint.
set -e
LEVEL=${LEVEL:-a}
EPOCHS=${EPOCHS:-100}          # reduce if compute-limited; the paper trains far longer
LOG=${LOG:-logs/movi_${LEVEL}_64}
mkdir -p $LOG

[ -d data/train ] || python download_movi.py --level $LEVEL --split train      --out_path data/train --max_videos ${TRAIN_VIDEOS:-1000}
[ -d data/eval  ] || python download_movi.py --level $LEVEL --split validation --out_path data/eval  --with_masks

python train.py --image_size 64 --data_path 'data/train/*' --log_path $LOG \
    --checkpoint_path $LOG/checkpoint.pt.tar --epochs $EPOCHS --batch_size ${BATCH:-24} --seed 0

python eval_fgari.py --model_path $LOG/checkpoint.pt.tar --data_path 'data/eval/*' \
    --image_size 64 --out_dir results/movi_${LEVEL}_64
