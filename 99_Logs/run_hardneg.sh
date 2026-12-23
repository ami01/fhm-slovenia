#!/bin/bash
cd /home/arora/manuscripts/FSM_Pipeline_LULC
E="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore"
PY=/home/arora/miniconda3/envs/rapids_env/bin/python
env $E FEATURE_SET=v2 TAG=v2_hardneg TRAIN_CSV=samples_train_10x_hardneg.csv $PY 00_Scripts/05v2_train.py > 99_Logs/05v2_train_hardneg.log 2>&1 || exit 1
env $E FEATURE_SET=v2 MODEL_TAG=v2_hardneg $PY 00_Scripts/06v2_predict.py > 99_Logs/06v2_predict_hardneg.log 2>&1 || exit 1
env $E MODEL_TAG=v2_hardneg $PY 00_Scripts/07w_prevalence_threshold.py > 99_Logs/07w_hardneg.log 2>&1
echo HARDNEG MAPS DONE >> 99_Logs/05v2_train_hardneg.log
env $E SAMPLE_SET=v2_hardneg MAP_SIZE=10x $PY 00_Scripts/08e_spatial_cv_v2.py > 99_Logs/08e_spatial_cv_hardneg.log 2>&1
echo HARDNEG ALL DONE >> 99_Logs/05v2_train_hardneg.log
