#!/bin/bash
# Resume Training Script for ROSE
# Resumes from the latest checkpoint in the output directory

# Configuration
PRETRAINED_MODEL_PATH="./models"
TRAIN_DATA="data/train_annotations.json"
VAL_DATA="data/val_annotations.json"
OUTPUT_DIR="outputs/rose_training"  # Same as original training

# Video/Image settings (should match original training)
SAMPLE_HEIGHT=480
SAMPLE_WIDTH=720
SAMPLE_FRAMES=49
SAMPLE_STRIDE=3

# Training settings (should match original training)
BATCH_SIZE=1
GRAD_ACCUM=8
LEARNING_RATE=1e-5
NUM_EPOCHS=100

# Memory optimization
MIXED_PRECISION="bf16"

# Resume from latest checkpoint
python train.py \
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
  --dataloader_num_workers 4 \
  --resume_from_checkpoint latest \
  --seed 42

echo "Training resumed from latest checkpoint!"
