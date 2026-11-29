#!/usr/bin/env bash
set -euo pipefail

# Run from the kohya-ss/sd-scripts repository root.
: "${BASE_MODEL:?Set BASE_MODEL to a local SDXL model directory or Hugging Face model id}"
: "${DATASET_CONFIG:?Set DATASET_CONFIG to the dataset TOML path}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the output directory}"

OUTPUT_NAME="${OUTPUT_NAME:-comfy-flash-cinematic-v1}"
EPOCHS="${EPOCHS:-8}"
NETWORK_DIM="${NETWORK_DIM:-32}"
NETWORK_ALPHA="${NETWORK_ALPHA:-16}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"

mkdir -p "$OUTPUT_DIR"

accelerate launch --num_cpu_threads_per_process=2 sdxl_train_network.py \
  --pretrained_model_name_or_path="$BASE_MODEL" \
  --dataset_config="$DATASET_CONFIG" \
  --output_dir="$OUTPUT_DIR" \
  --output_name="$OUTPUT_NAME" \
  --save_model_as=safetensors \
  --network_module=networks.lora \
  --network_dim="$NETWORK_DIM" \
  --network_alpha="$NETWORK_ALPHA" \
  --learning_rate="$LEARNING_RATE" \
  --optimizer_type=AdamW8bit \
  --lr_scheduler=cosine \
  --max_train_epochs="$EPOCHS" \
  --save_every_n_epochs=2 \
  --save_precision=fp16 \
  --mixed_precision=fp16 \
  --network_train_unet_only \
  --cache_latents \
  --cache_text_encoder_outputs \
  --gradient_checkpointing \
  --sdpa \
  --seed=42
