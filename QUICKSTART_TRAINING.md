# Quick Start Guide for ROSE Training

Get started training ROSE in 5 minutes!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Download Base Model

Download the Wan2.1-Fun-1.3B-InP base model and place it in `models/` directory:

```
models/
├── Wan2.1_VAE.pth
├── models_t5_umt5-xxl-enc-bf16.pth
└── models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
```

## Step 3: Prepare Your Data

Create a JSON annotation file (`data/train_annotations.json`):

```json
[
  {
    "file_path": "data/videos/video_001.mp4",
    "text": "Remove the person with their shadow",
    "type": "video"
  },
  {
    "file_path": "data/images/image_001.jpg",
    "text": "Remove the object",
    "type": "image"
  }
]
```

See `data/train_annotations_example.json` and `data/train_annotations_example.csv` for more examples.

## Step 4: Start Training

### Option A: Single GPU (Easiest)

```bash
bash scripts/train_single_gpu.sh
```

### Option B: Multi-GPU

First configure accelerate:
```bash
accelerate config
```

Then launch training:
```bash
bash scripts/train_multi_gpu.sh
```

### Option C: Custom Training

```bash
python train.py \
  --pretrained_model_path ./models \
  --train_data_path data/train_annotations.json \
  --output_dir outputs/my_training \
  --sample_size 480 720 \
  --sample_n_frames 49 \
  --train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --num_train_epochs 100 \
  --mixed_precision bf16 \
  --gradient_checkpointing \
  --use_ema
```

## Step 5: Monitor Training

Open TensorBoard to watch training progress:

```bash
tensorboard --logdir outputs/rose_training/logs
```

Visit http://localhost:6006

## Step 6: Resume Training (if interrupted)

```bash
bash scripts/resume_training.sh
```

Or manually:
```bash
python train.py \
  --resume_from_checkpoint latest \
  --output_dir outputs/rose_training \
  ...  # same args as original training
```

## Step 7: Use Your Trained Model

After training completes, your model will be saved in:
```
outputs/rose_training/transformer_final/
outputs/rose_training/transformer_final_ema/  # If using EMA
```

Run inference:
```bash
python inference.py \
  --model_path outputs/rose_training/transformer_final \
  --video_path test_video.mp4 \
  --prompt "Remove the person"
```

## Memory Requirements

- **24GB GPU** (RTX 3090/4090): Set `sample_n_frames=33`, `batch_size=1`, enable gradient checkpointing
- **40GB GPU** (A100 40GB): Set `sample_n_frames=49`, `batch_size=1`, enable gradient checkpointing
- **80GB GPU** (A100 80GB): Set `sample_n_frames=49`, `batch_size=2`, can disable gradient checkpointing

## Common Issues

### Out of Memory?
- Reduce `sample_n_frames` (49 → 33 → 17)
- Reduce `batch_size` to 1
- Enable `--gradient_checkpointing`
- Reduce resolution: `--sample_size 384 576`

### Slow Training?
- Increase `dataloader_num_workers` (4 → 8)
- Use `--mixed_precision bf16` (A100) or `fp16` (V100)
- Use multi-GPU training
- Use faster storage (NVMe SSD)

### NaN Loss?
- Reduce learning rate (1e-5 → 5e-6)
- Use `--mixed_precision bf16` (more stable than fp16)
- Increase warmup steps: `--lr_warmup_steps 1000`

## Next Steps

- Read the full [TRAINING.md](TRAINING.md) guide for detailed information
- Experiment with different hyperparameters
- Fine-tune on domain-specific data
- Share your trained model!

## Support

- GitHub: https://github.com/Kunbyte-AI/ROSE
- Issues: https://github.com/Kunbyte-AI/ROSE/issues
- Paper: https://arxiv.org/abs/2508.18633

Happy training! 🚀
