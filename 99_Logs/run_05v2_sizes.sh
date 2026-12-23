#!/bin/bash
# v2 models at the four smaller sample sizes (10x already trained), for the sampling-intensity and SHAP analyses
cd /home/arora/manuscripts/FSM_Pipeline_LULC
for S in 1x 2x 3x 4x; do
  env FEATURE_SET=v2 MAP_SIZE=$S CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore \
    /home/arora/miniconda3/envs/rapids_env/bin/python 00_Scripts/05v2_train.py > 99_Logs/05v2_train_v2_$S.log 2>&1
  echo "$S rc=$?" >> 99_Logs/run_05v2_sizes.log
done
echo SIZES DONE >> 99_Logs/run_05v2_sizes.log
