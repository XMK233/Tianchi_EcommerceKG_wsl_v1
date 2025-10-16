#!/bin/bash

# 单GPU训练
echo "Starting single GPU training..."
deepspeed train.py --deepspeed --deepspeed_config ds_config.json --epochs 10

# 多GPU训练（如果有多个GPU）
# echo "Starting multi-GPU training..."
# deepspeed train.py --deepspeed --deepspeed_config ds_config.json --epochs 10 --num_gpus 2