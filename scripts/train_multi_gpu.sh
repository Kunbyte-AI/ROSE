#!/bin/bash
# Multi-GPU Training Script for ROSE using Accelerate
# Make sure to run `accelerate config` first to configure your setup

# Configuration
PRETRAINED_MODEL_PATH="./models"
TRAIN_DATA="data/train_annotations.json"
VAL_DATA="data/val_annotations.json"
OUTPUT_DIR="outputs/rose_training_multi_gpu"

# Video/Image settings
SAMPLE_HEIGHT=480
SAMPLE_WIDTH=720
SAMPLE_FRAMES=49  # Must be 16n+1 (17, 33, 49, 65, etc.)
SAMPLE_STRIDE=3

# Training settings (adjust for multi-GPU)
BATCH_SIZE=2  # Per GPU
GRAD_ACCUM=2  # Effective batch = BATCH_SIZE * GRAD_ACCUM * NUM_GPUS
LEARNING_RATE=1e-5
NUM_EPOCHS=100

# Memory optimization
MIXED_PRECISION="bf16"  # Use "fp16" for V100, "bf16" for A100/H100

# Launch training with accelerate
accelerate launch train.py \
  --pretrained_model_path $PRETRAINED_MODEL_PATH \
  --train_data_path $TRAIN_DATA \
  --val_data_path $VAL_DATA \
  --output_dir $OUTPUT_DIR \
  --sample_size $SAMPLE_HEIGHT $SAMPLE_WIDTH \
  --sample_n_frames $SAMPLE_FRAMES \
  --sample_stride $SAMPLE_STRIDE \
  --train_batch_size $BATCH_SIZE \
  --gradient_accumulation_steps $GRAD_ACCUM \
  --learning_rate $LEARNING_RATE \
  --num_train_epochs $NUM_EPOCHS \
  --mixed_precision $MIXED_PRECISION \
  --gradient_checkpointing \
  --use_ema \
  --ema_decay 0.9999 \
  --lr_scheduler constant_with_warmup \
  --lr_warmup_steps 500 \
  --checkpointing_steps 500 \
  --validation_steps 500 \
  --max_checkpoints 5 \
  --dataloader_num_workers 8 \
  --seed 42
