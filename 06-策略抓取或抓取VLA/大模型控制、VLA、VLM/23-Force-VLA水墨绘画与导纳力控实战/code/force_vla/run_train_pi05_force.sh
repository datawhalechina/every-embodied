#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

FORCE_ROOT=/data/Data14TB2/ddc_painting_vla_force
OUT_DIR=${FORCE_ROOT}/runs/pi05_force_v1
LOG_FILE=${FORCE_ROOT}/logs/train_pi05_force_v1.log

rm -rf "${OUT_DIR}"
mkdir -p "${FORCE_ROOT}/logs" "${FORCE_ROOT}/reports"

/data/Data14TB/envs/every-embodied-omy-pi05-061/bin/lerobot-train \
  --dataset.repo_id=ddc/p7_painting_force_v1 \
  --dataset.root=${FORCE_ROOT}/datasets/p7_painting_force_v1 \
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
  --steps=4000 \
  --log_freq=25 \
  --eval_steps=500 \
  --save_checkpoint=true \
  --save_freq=2000 \
  --output_dir=${OUT_DIR} \
  --job_name=p7_painting_force_pi05_v1 \
  --wandb.enable=false 2>&1 | tee "${LOG_FILE}"

