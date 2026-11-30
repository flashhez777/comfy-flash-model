#!/usr/bin/env bash
set -Eeuo pipefail

# Run from the kohya-ss/sd-scripts repository root.
# Defaults prioritize reduced VRAM use; override settings through environment variables.
: "${BASE_MODEL:?Set BASE_MODEL to a local SDXL model directory or Hugging Face model id}"
: "${DATASET_CONFIG:?Set DATASET_CONFIG to the dataset TOML path}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the output directory}"

OUTPUT_NAME="${OUTPUT_NAME:-comfy-flash-cinematic-v1}"
EPOCHS="${EPOCHS:-8}"
NETWORK_DIM="${NETWORK_DIM:-16}"
NETWORK_ALPHA="${NETWORK_ALPHA:-8}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
MIXED_PRECISION="${MIXED_PRECISION:-fp16}"
SAVE_PRECISION="${SAVE_PRECISION:-fp16}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-AdamW8bit}"
CPU_THREADS="${CPU_THREADS:-2}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"

case "$MIXED_PRECISION" in
  fp16|bf16|no) ;;
  *) echo "MIXED_PRECISION must be fp16, bf16, or no" >&2; exit 2 ;;
esac
case "$SAVE_PRECISION" in
  fp16|bf16) ;;
  *) echo "SAVE_PRECISION must be fp16 or bf16" >&2; exit 2 ;;
esac
for value in "$EPOCHS" "$NETWORK_DIM" "$NETWORK_ALPHA" "$CPU_THREADS" "$DATALOADER_WORKERS" "$GRADIENT_ACCUMULATION_STEPS"; do
  if ! [[ "$value" =~ ^[0-9]+$ ]] || (( value < 1 )); then
    echo "Numeric training settings must be positive integers." >&2
    exit 2
  fi
done
if [[ ! -f "$DATASET_CONFIG" ]]; then
  echo "Dataset TOML not found: $DATASET_CONFIG" >&2
  exit 2
fi
if [[ ! -f "sdxl_train_network.py" ]]; then
  echo "Run this script from the kohya-ss/sd-scripts repository root." >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"

ARGS=(
  --pretrained_model_name_or_path="$BASE_MODEL"
  --dataset_config="$DATASET_CONFIG"
  --output_dir="$OUTPUT_DIR"
  --output_name="$OUTPUT_NAME"
  --save_model_as=safetensors
  --network_module=networks.lora
  --network_dim="$NETWORK_DIM"
  --network_alpha="$NETWORK_ALPHA"
  --learning_rate="$LEARNING_RATE"
  --optimizer_type="$OPTIMIZER_TYPE"
  --lr_scheduler=cosine
  --max_train_epochs="$EPOCHS"
  --save_every_n_epochs=2
  --save_precision="$SAVE_PRECISION"
  --mixed_precision="$MIXED_PRECISION"
  --network_train_unet_only
  --cache_latents
  --cache_text_encoder_outputs
  --gradient_checkpointing
  --max_data_loader_n_workers="$DATALOADER_WORKERS"
  --gradient_accumulation_steps="$GRADIENT_ACCUMULATION_STEPS"
  --max_grad_norm=1
  --sdpa
  --seed=42
)

if [[ "$MIXED_PRECISION" == "fp16" ]]; then
  ARGS+=(--no_half_vae)
fi

echo "Starting Flash Cinematic SDXL LoRA training"
echo "Optimizer: $OPTIMIZER_TYPE | mixed precision: $MIXED_PRECISION | LoRA rank: $NETWORK_DIM"
echo "For lower VRAM, reduce the dataset TOML resolution to 768 or 512 and keep batch_size=1."
echo "On AMD/Intel systems, use a compatible PyTorch build and consider OPTIMIZER_TYPE=AdamW."

accelerate launch \
  --num_cpu_threads_per_process="$CPU_THREADS" \
  --gradient_accumulation_steps="$GRADIENT_ACCUMULATION_STEPS" \
  sdxl_train_network.py "${ARGS[@]}"
