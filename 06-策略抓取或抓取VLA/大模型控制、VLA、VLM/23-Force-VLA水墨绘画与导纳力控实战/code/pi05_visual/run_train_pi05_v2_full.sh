#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

VLA_ROOT=/data/Data14TB2/ddc_painting_vla
OUT_DIR=${VLA_ROOT}/runs/pi05_ab_v2_full
LOG_FILE=${VLA_ROOT}/logs/train_pi05_v2_full.log

rm -rf "${OUT_DIR}"
mkdir -p "${VLA_ROOT}/logs" "${VLA_ROOT}/reports"

/data/Data14TB/envs/every-embodied-omy-pi05-061/bin/lerobot-train \
  --dataset.repo_id=ddc/p7_painting_ab_v2_400ep \
  --dataset.root=${VLA_ROOT}/datasets/p7_painting_ab_v2_400ep \
  --dataset.eval_split=0.1 \
  --policy.type=pi05 \
  --policy.pretrained_path=/data/Data14TB2/cache/Data14TB/huggingface/lerobot_pi05_base_7de663972b \
  --policy.dtype=bfloat16 \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.gradient_checkpointing=true \
  --policy.chunk_size=50 \
  --policy.n_action_steps=10 \
  --policy.push_to_hub=false \
  --batch_size=24 \
  --num_workers=8 \
  --steps=8000 \
  --log_freq=25 \
  --eval_steps=500 \
  --save_checkpoint=true \
  --save_freq=2000 \
  --output_dir=${OUT_DIR} \
  --job_name=p7_painting_ab_pi05_v2_full \
  --wandb.enable=false

/data/Data14TB/envs/every-embodied-omy-pi05-061/bin/python ${VLA_ROOT}/parse_train_logs.py "${LOG_FILE}" "${VLA_ROOT}/reports"
