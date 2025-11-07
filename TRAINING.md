# ROSE Training Guide

This guide explains how to train the ROSE (Remove Objects with Side Effects in Videos) model.

## Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Data Preparation](#data-preparation)
- [Training Configuration](#training-configuration)
- [Running Training](#running-training)
- [Hardware Requirements](#hardware-requirements)
- [Monitoring Training](#monitoring-training)
- [Resuming Training](#resuming-training)
- [Troubleshooting](#troubleshooting)

## Overview

ROSE training involves fine-tuning only the **WanTransformer3D** component (1.3B parameters) while keeping other components frozen:
- ✅ **Trainable**: WanTransformer3D
- ❌ **Frozen**: VAE, Text Encoder (T5), Image Encoder (CLIP)

The training uses flow-matching diffusion for video inpainting with automatic mask generation.

## Prerequisites

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Download base model**:
Download the Wan2.1-Fun-1.3B-InP base model from Alibaba/HuggingFace and place it in the `models/` directory:
```bash
# Structure should be:
# models/
# ├── Wan2.1_VAE.pth
# ├── models_t5_umt5-xxl-enc-bf16.pth
# └── models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
```

3. **Download ROSE transformer weights** (optional, for fine-tuning):
```bash
# If starting from ROSE pretrained weights
# Place in weights/transformer/
```

## Data Preparation

### Step 1: Prepare Your Videos/Images

Organize your data in a directory structure:
```
data/
├── videos/
│   ├── video_001.mp4
│   ├── video_002.mp4
│   └── ...
├── images/
│   ├── image_001.jpg
│   ├── image_002.png
│   └── ...
```

### Step 2: Create Annotation File

Create a JSON or CSV annotation file describing your data. Two formats are supported:

**JSON Format** (`data/train_annotations.json`):
```json
[
  {
    "file_path": "data/videos/video_001.mp4",
    "text": "Remove the person walking with their shadow",
    "type": "video"
  },
  {
    "file_path": "data/images/image_001.jpg",
    "text": "Remove the object from the scene",
    "type": "image"
  }
]
```

**CSV Format** (`data/train_annotations.csv`):
```csv
file_path,text,type
data/videos/video_001.mp4,Remove the person walking with their shadow,video
data/images/image_001.jpg,Remove the object from the scene,image
```

**Important Notes**:
- `file_path`: Absolute or relative path to video/image file
- `text`: Text description of what to remove (supports unconditional training with text dropout)
- `type`: Either "video" or "image"
- Videos can be: `.mp4`, `.avi`, `.mov`, etc.
- Images can be: `.jpg`, `.png`, `.jpeg`, etc.

### Step 3: Create Validation Set (Optional)

Create a separate annotation file for validation:
```json
// data/val_annotations.json
[
  {
    "file_path": "data/videos/val_001.mp4",
    "text": "Remove the car with reflection",
    "type": "video"
  }
]
```

## Training Configuration

### Quick Start with Config File

The easiest way to configure training is using a YAML config file:

```bash
# Edit configs/train_config.yaml with your settings
nano configs/train_config.yaml
```

Key settings to customize:
```yaml
# Data paths
pretrained_model_path: "./models"
train_data_path: "data/train_annotations.json"
val_data_path: "data/val_annotations.json"

# Video settings
sample_size: [480, 720]  # Height x Width
sample_n_frames: 49  # Must be 16n+1 (17, 33, 49, 65, etc.)

# Training
train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1.0e-5
num_train_epochs: 100

# Memory optimization
mixed_precision: "bf16"
gradient_checkpointing: true
```

### Hardware-Specific Presets

**Single GPU (24GB VRAM)** - RTX 3090, RTX 4090:
```yaml
train_batch_size: 1
gradient_accumulation_steps: 8
sample_n_frames: 33
mixed_precision: "bf16"
gradient_checkpointing: true
```

**Single GPU (40GB VRAM)** - A100 40GB:
```yaml
train_batch_size: 1
gradient_accumulation_steps: 4
sample_n_frames: 49
mixed_precision: "bf16"
gradient_checkpointing: true
```

**Single GPU (80GB VRAM)** - A100 80GB, H100:
```yaml
train_batch_size: 2
gradient_accumulation_steps: 4
sample_n_frames: 49
mixed_precision: "bf16"
gradient_checkpointing: false
```

**Multi-GPU (8x A100)** - Distributed training:
```yaml
train_batch_size: 2
gradient_accumulation_steps: 2
sample_n_frames: 49
mixed_precision: "bf16"
gradient_checkpointing: false
```

## Running Training

### Single GPU Training

**Using command line arguments**:
```bash
python train.py \
  --pretrained_model_path ./models \
  --train_data_path data/train_annotations.json \
  --val_data_path data/val_annotations.json \
  --sample_size 480 720 \
  --sample_n_frames 49 \
  --train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-5 \
  --num_train_epochs 100 \
  --mixed_precision bf16 \
  --gradient_checkpointing \
  --use_ema \
  --output_dir outputs/rose_training \
  --checkpointing_steps 500 \
  --validation_steps 500
```

**Using config file** (recommended):
```bash
# Load all settings from YAML (not yet implemented in train.py, use CLI args)
# TODO: Add config file loading to train.py
python train.py --config configs/train_config.yaml
```

### Multi-GPU Training with Accelerate

**Step 1: Configure Accelerate**:
```bash
accelerate config
```

Answer the prompts:
- Compute environment: This machine
- Which type of machine: Multi-GPU
- How many machines: 1
- Number of GPUs: (your GPU count)
- Mixed precision: bf16 or fp16
- etc.

**Step 2: Launch training**:
```bash
accelerate launch train.py \
  --pretrained_model_path ./models \
  --train_data_path data/train_annotations.json \
  --train_batch_size 2 \
  --gradient_accumulation_steps 2 \
  --num_train_epochs 100 \
  --mixed_precision bf16 \
  --output_dir outputs/rose_training
```

### Fine-tuning from ROSE Checkpoint

If you want to fine-tune from the ROSE pretrained weights:
```bash
python train.py \
  --pretrained_model_path ./models \
  --transformer_path ./weights/transformer \
  --train_data_path data/train_annotations.json \
  --learning_rate 5e-6 \
  --num_train_epochs 50 \
  --output_dir outputs/rose_finetuning
```

## Hardware Requirements

### Minimum Requirements

- **GPU**: NVIDIA GPU with 24GB+ VRAM (RTX 3090, RTX 4090, A100)
- **RAM**: 32GB+ system RAM
- **Storage**: 100GB+ for model, data, and checkpoints
- **CUDA**: 11.8 or 12.x

### Recommended for Best Performance

- **GPU**: NVIDIA A100 (40GB/80GB) or H100
- **RAM**: 64GB+ system RAM
- **Storage**: 500GB+ NVMe SSD
- **Multi-GPU**: 4-8 GPUs for faster training

### Training Time Estimates

- **Single A100 40GB**: ~5-10 days for 100 epochs on 10K videos
- **Single A100 80GB**: ~4-8 days for 100 epochs on 10K videos
- **8x A100 80GB**: ~12-24 hours for 100 epochs on 10K videos

## Monitoring Training

### TensorBoard

Training logs are automatically saved to TensorBoard:
```bash
tensorboard --logdir outputs/rose_training/logs
```

Open `http://localhost:6006` in your browser to view:
- Training loss curves
- Learning rate schedules
- Validation samples (if enabled)

### Output Directory Structure

```
outputs/rose_training/
├── checkpoint-500/
│   ├── transformer/          # Transformer weights
│   ├── transformer_ema/      # EMA transformer weights (if enabled)
│   └── optimizer.pt          # Optimizer state
├── checkpoint-1000/
├── validation-500/
│   ├── sample_0.mp4
│   ├── sample_1.mp4
│   └── ...
├── transformer_final/         # Final trained model
├── transformer_final_ema/     # Final EMA model
└── logs/
    └── events.out.tfevents.*  # TensorBoard logs
```

## Resuming Training

### Resume from Latest Checkpoint

```bash
python train.py \
  --pretrained_model_path ./models \
  --train_data_path data/train_annotations.json \
  --output_dir outputs/rose_training \
  --resume_from_checkpoint latest
```

### Resume from Specific Checkpoint

```bash
python train.py \
  --pretrained_model_path ./models \
  --train_data_path data/train_annotations.json \
  --output_dir outputs/rose_training \
  --resume_from_checkpoint checkpoint-1000
```

## Troubleshooting

### Out of Memory (OOM) Errors

**Solutions**:
1. Reduce `train_batch_size` to 1
2. Increase `gradient_accumulation_steps` (maintains effective batch size)
3. Reduce `sample_n_frames` (e.g., 49 → 33 → 17)
4. Enable `gradient_checkpointing`
5. Reduce `sample_size` (e.g., [480, 720] → [384, 576])
6. Use `mixed_precision="fp16"` or `"bf16"`

### Slow Training Speed

**Solutions**:
1. Enable `mixed_precision="bf16"` (A100/H100) or `"fp16"` (V100)
2. Increase `dataloader_num_workers` (e.g., 4 → 8)
3. Use faster storage (NVMe SSD)
4. Disable `gradient_checkpointing` if memory permits
5. Use multi-GPU training with Accelerate
6. Reduce validation frequency (`validation_steps`)

### Poor Results

**Solutions**:
1. Increase training epochs (100+)
2. Adjust learning rate (try 5e-6 or 2e-5)
3. Increase dataset size and diversity
4. Ensure high-quality annotations (clear text descriptions)
5. Enable EMA (`--use_ema`)
6. Try different `text_dropout_prob` (0.0 to 0.3)
7. Fine-tune from ROSE checkpoint instead of scratch

### NaN Loss

**Solutions**:
1. Reduce learning rate (1e-5 → 5e-6)
2. Enable `mixed_precision="bf16"` (more stable than fp16)
3. Reduce `max_grad_norm` (1.0 → 0.5)
4. Check for corrupted data in dataset
5. Increase warmup steps (`lr_warmup_steps=1000`)

### Video Format Errors

**Supported formats**: mp4, avi, mov, mkv, webm

If you get decoding errors:
1. Re-encode videos to standard format:
   ```bash
   ffmpeg -i input.mp4 -c:v libx264 -preset fast -crf 23 output.mp4
   ```
2. Ensure all videos have consistent FPS
3. Check for corrupted video files

## Advanced Features

### LoRA Fine-tuning (Memory Efficient)

To enable LoRA for efficient fine-tuning (not yet implemented in train.py):
```python
# TODO: Add LoRA support to train.py
# This would reduce trainable parameters from 1.3B to ~10-100M
```

### Multi-Resolution Training

Enable bucket sampling for variable resolution training:
```bash
python train.py \
  --use_bucket_sampler \
  ...
```

### Custom Mask Generation

Masks are automatically generated during training. The dataset supports 10 mask types:
- Full video masks
- Temporal patterns (beginning, end, middle)
- Spatial boxes (random positions)
- Ellipses
- Per-frame random masks
- Noise-based masks

## Next Steps

After training:

1. **Inference with trained model**:
   ```bash
   python inference.py \
     --model_path outputs/rose_training/transformer_final \
     --video_path test_video.mp4
   ```

2. **Evaluate on test set**: Create evaluation metrics script

3. **Share your model**: Upload to HuggingFace Hub

4. **Fine-tune further**: Continue training on domain-specific data

## Citation

If you use this training code, please cite the ROSE paper:

```bibtex
@article{rose2025,
  title={ROSE: Remove Objects with Side Effects in Videos},
  author={...},
  journal={NeurIPS},
  year={2025}
}
```

## Support

- **GitHub Issues**: https://github.com/Kunbyte-AI/ROSE/issues
- **Paper**: https://arxiv.org/abs/2508.18633
- **HuggingFace**: (ROSE model page)

## License

See the LICENSE file in the repository root.
