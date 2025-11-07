#!/usr/bin/env python3
"""
ROSE Training Script
Train the WanTransformer3D model for video inpainting with side effects removal.
Only the Transformer3D is trained while VAE, text encoder, and image encoder are frozen.
"""

import argparse
import logging
import math
import os
import random
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel, compute_loss_weighting_for_sd3
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from rose.data.bucket_sampler import AspectRatioBatchImageVideoSampler
from rose.data.dataset_image_video import ImageVideoDataset
from rose.models.wan_image_encoder import WanImageEncoder
from rose.models.wan_text_encoder import WanT5EncoderModel
from rose.models.wan_transformer3d import WanTransformer3DModel
from rose.models.wan_vae import AutoencoderKLWan
from rose.pipeline.pipeline_wan_fun_inpaint import WanFunInpaintPipeline

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train ROSE video inpainting model")

    # Model paths
    parser.add_argument(
        "--pretrained_model_path",
        type=str,
        required=True,
        help="Path to pretrained Wan2.1 model directory containing VAE, encoders, etc.",
    )
    parser.add_argument(
        "--transformer_path",
        type=str,
        default=None,
        help="Path to pretrained transformer weights (if resuming or fine-tuning)",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default="configs/wan2.1/wan_civitai.yaml",
        help="Path to model configuration YAML file",
    )

    # Data
    parser.add_argument(
        "--train_data_path",
        type=str,
        required=True,
        help="Path to training data annotation file (.json or .csv)",
    )
    parser.add_argument(
        "--val_data_path",
        type=str,
        default=None,
        help="Path to validation data annotation file (.json or .csv)",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        nargs=2,
        default=[480, 720],
        help="Video resolution (height width)",
    )
    parser.add_argument(
        "--sample_n_frames",
        type=int,
        default=49,
        help="Number of frames to sample (must be 16n+1: 17, 33, 49, etc.)",
    )
    parser.add_argument(
        "--sample_stride",
        type=int,
        default=3,
        help="Frame sampling stride",
    )

    # Training hyperparameters
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=100,
        help="Total number of training epochs",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=1,
        help="Batch size per device during training",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=4,
        help="Number of update steps to accumulate gradients",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="Initial learning rate",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant_with_warmup",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
        help="Learning rate scheduler type",
    )
    parser.add_argument(
        "--lr_warmup_steps",
        type=int,
        default=500,
        help="Number of warmup steps for learning rate scheduler",
    )
    parser.add_argument(
        "--adam_beta1",
        type=float,
        default=0.9,
        help="Beta1 for AdamW optimizer",
    )
    parser.add_argument(
        "--adam_beta2",
        type=float,
        default=0.999,
        help="Beta2 for AdamW optimizer",
    )
    parser.add_argument(
        "--adam_weight_decay",
        type=float,
        default=1e-2,
        help="Weight decay for AdamW optimizer",
    )
    parser.add_argument(
        "--adam_epsilon",
        type=float,
        default=1e-8,
        help="Epsilon for AdamW optimizer",
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Max gradient norm for clipping",
    )

    # Mixed precision and memory optimization
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="bf16",
        choices=["no", "fp16", "bf16"],
        help="Mixed precision training mode",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to save memory",
    )
    parser.add_argument(
        "--use_ema",
        action="store_true",
        help="Use Exponential Moving Average for model weights",
    )
    parser.add_argument(
        "--ema_decay",
        type=float,
        default=0.9999,
        help="EMA decay rate",
    )

    # Data augmentation
    parser.add_argument(
        "--text_dropout_prob",
        type=float,
        default=0.1,
        help="Probability to drop text conditioning (unconditional training)",
    )
    parser.add_argument(
        "--video_length_drop_prob",
        type=float,
        default=0.1,
        help="Probability to drop video length",
    )

    # Logging and saving
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/rose_training",
        help="Output directory for checkpoints and logs",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default=None,
        help="TensorBoard logging directory (default: output_dir/logs)",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help="Save checkpoint every N steps",
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=500,
        help="Run validation every N steps",
    )
    parser.add_argument(
        "--validation_prompts",
        type=str,
        nargs="+",
        default=None,
        help="Prompts for validation video generation",
    )
    parser.add_argument(
        "--max_checkpoints",
        type=int,
        default=5,
        help="Maximum number of checkpoints to keep",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )

    # Distributed training
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=4,
        help="Number of subprocesses for data loading",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="For distributed training: local_rank",
    )

    # Bucket sampling
    parser.add_argument(
        "--use_bucket_sampler",
        action="store_true",
        help="Use aspect ratio bucket sampler for multi-resolution training",
    )

    args = parser.parse_args()

    # Validate frame count
    if (args.sample_n_frames - 1) % 16 != 0:
        raise ValueError(f"sample_n_frames must be 16n+1 (17, 33, 49, etc.), got {args.sample_n_frames}")

    return args


def main():
    args = parse_args()

    # Setup accelerator
    logging_dir = Path(args.output_dir) / "logs" if args.logging_dir is None else Path(args.logging_dir)
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.output_dir,
        logging_dir=str(logging_dir),
    )

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with="tensorboard",
        project_config=accelerator_project_config,
    )

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    # Set seed for reproducibility
    if args.seed is not None:
        set_seed(args.seed)

    # Create output directory
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(logging_dir, exist_ok=True)

    # Load configuration
    logger.info(f"Loading configuration from {args.config_path}")
    config = OmegaConf.load(args.config_path)

    # Load models
    logger.info("Loading models...")
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # 1. Load VAE (frozen)
    logger.info("Loading VAE...")
    vae_path = os.path.join(args.pretrained_model_path, config.vae_kwargs.vae_subpath)
    vae = AutoencoderKLWan.from_pretrained(vae_path).to(accelerator.device, dtype=weight_dtype)
    vae.requires_grad_(False)
    vae.eval()

    # 2. Load Text Encoder (frozen)
    logger.info("Loading Text Encoder...")
    text_encoder_path = os.path.join(args.pretrained_model_path, config.text_encoder_kwargs.text_encoder_subpath)
    tokenizer_path = config.text_encoder_kwargs.tokenizer_subpath

    text_encoder = WanT5EncoderModel.from_pretrained(text_encoder_path).to(accelerator.device, dtype=weight_dtype)
    text_encoder.requires_grad_(False)
    text_encoder.eval()

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    # 3. Load Image Encoder (frozen)
    logger.info("Loading Image Encoder...")
    image_encoder_path = os.path.join(args.pretrained_model_path, config.image_encoder_kwargs.image_encoder_subpath)
    image_encoder = WanImageEncoder.from_pretrained(image_encoder_path).to(accelerator.device, dtype=weight_dtype)
    image_encoder.requires_grad_(False)
    image_encoder.eval()

    # 4. Load Transformer3D (trainable)
    logger.info("Loading Transformer3D...")
    if args.transformer_path:
        transformer = WanTransformer3DModel.from_pretrained(args.transformer_path)
    else:
        # Initialize from scratch or load base weights
        transformer_config = config.transformer_additional_kwargs
        transformer = WanTransformer3DModel(**transformer_config)

    transformer = transformer.to(accelerator.device, dtype=weight_dtype)
    transformer.requires_grad_(True)
    transformer.train()

    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()

    # 5. Load Noise Scheduler
    logger.info("Loading Noise Scheduler...")
    scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=config.scheduler_kwargs.num_train_timesteps,
        shift=config.scheduler_kwargs.shift,
    )

    # Count trainable parameters
    trainable_params = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {trainable_params:,} ({trainable_params / 1e9:.2f}B)")

    # Setup optimizer
    optimizer = torch.optim.AdamW(
        transformer.parameters(),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # Setup EMA
    ema_transformer = None
    if args.use_ema:
        ema_transformer = EMAModel(
            transformer.parameters(),
            decay=args.ema_decay,
            model_cls=WanTransformer3DModel,
            model_config=transformer.config,
        )

    # Load dataset
    logger.info(f"Loading training dataset from {args.train_data_path}")
    train_dataset = ImageVideoDataset(
        ann_path=args.train_data_path,
        sample_size=args.sample_size,
        sample_stride=args.sample_stride,
        sample_n_frames=args.sample_n_frames,
        text_drop_ratio=args.text_dropout_prob,
        video_length_drop_ratio=args.video_length_drop_prob,
    )

    # Setup data loader
    if args.use_bucket_sampler:
        batch_sampler = AspectRatioBatchImageVideoSampler(
            dataset=train_dataset,
            batch_size=args.train_batch_size,
        )
        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            num_workers=args.dataloader_num_workers,
            collate_fn=train_dataset.collate_fn if hasattr(train_dataset, 'collate_fn') else None,
        )
    else:
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=args.train_batch_size,
            shuffle=True,
            num_workers=args.dataloader_num_workers,
            collate_fn=train_dataset.collate_fn if hasattr(train_dataset, 'collate_fn') else None,
        )

    # Setup learning rate scheduler
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    max_train_steps = args.num_train_epochs * num_update_steps_per_epoch

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=max_train_steps * accelerator.num_processes,
    )

    # Prepare with accelerator
    transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, train_dataloader, lr_scheduler
    )

    if args.use_ema:
        ema_transformer.to(accelerator.device)

    # Resume from checkpoint
    global_step = 0
    first_epoch = 0

    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = args.resume_from_checkpoint
        else:
            # Get the most recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is not None:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            global_step = int(path.split("-")[1])

            first_epoch = global_step // num_update_steps_per_epoch

    # Setup TensorBoard
    if accelerator.is_main_process:
        writer = SummaryWriter(log_dir=logging_dir)

    # Training loop
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {max_train_steps}")

    progress_bar = tqdm(
        range(global_step, max_train_steps),
        disable=not accelerator.is_local_main_process,
        desc="Steps",
    )

    for epoch in range(first_epoch, args.num_train_epochs):
        transformer.train()
        train_loss = 0.0

        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(transformer):
                # Get video, mask, and text from batch
                pixel_values = batch["pixel_values"].to(accelerator.device, dtype=weight_dtype)  # (B, C, F, H, W)
                masks = batch.get("mask", None)
                if masks is not None:
                    masks = masks.to(accelerator.device, dtype=weight_dtype)
                text = batch.get("text", [""] * pixel_values.shape[0])

                # Encode video to latent space
                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor

                    # Encode text
                    text_inputs = tokenizer(
                        text,
                        padding="max_length",
                        max_length=config.text_encoder_kwargs.text_length,
                        truncation=True,
                        return_tensors="pt",
                    ).to(accelerator.device)
                    text_embeddings = text_encoder(text_inputs.input_ids, text_inputs.attention_mask)

                    # Encode reference image (first frame)
                    reference_frames = pixel_values[:, :, 0:1, :, :]  # (B, C, 1, H, W)
                    reference_frames = reference_frames.squeeze(2)  # (B, C, H, W)
                    image_embeddings = image_encoder(reference_frames)

                # Sample noise
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]

                # Sample timesteps
                timesteps = torch.randint(
                    0,
                    scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=latents.device,
                ).long()

                # Add noise to latents (forward diffusion)
                noisy_latents = scheduler.add_noise(latents, noise, timesteps)

                # Get sigmas for flow matching
                sigmas = scheduler.sigmas[timesteps].to(latents.device)
                while len(sigmas.shape) < len(noisy_latents.shape):
                    sigmas = sigmas.unsqueeze(-1)

                # Predict noise
                model_pred = transformer(
                    hidden_states=noisy_latents,
                    timestep=timesteps,
                    encoder_hidden_states=text_embeddings,
                    image_hidden_states=image_embeddings,
                    return_dict=False,
                )[0]

                # Calculate loss
                # For flow matching, we predict the velocity (noise direction)
                target = noise

                # Compute loss weights
                weighting = compute_loss_weighting_for_sd3(
                    weighting_scheme="logit_normal",
                    sigmas=sigmas.squeeze(),
                )

                loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
                loss = loss.mean(dim=list(range(1, len(loss.shape))))  # Average over all dims except batch
                loss = (loss * weighting).mean()

                # Backpropagation
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(transformer.parameters(), args.max_grad_norm)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Update EMA
            if accelerator.sync_gradients:
                if args.use_ema:
                    ema_transformer.step(transformer.parameters())

                progress_bar.update(1)
                global_step += 1
                train_loss += loss.detach().item()

                # Logging
                if global_step % 10 == 0:
                    avg_loss = train_loss / 10
                    train_loss = 0.0

                    logs = {
                        "loss": avg_loss,
                        "lr": lr_scheduler.get_last_lr()[0],
                        "epoch": epoch,
                    }
                    progress_bar.set_postfix(**logs)

                    if accelerator.is_main_process:
                        writer.add_scalar("train/loss", avg_loss, global_step)
                        writer.add_scalar("train/lr", lr_scheduler.get_last_lr()[0], global_step)

                # Save checkpoint
                if global_step % args.checkpointing_steps == 0:
                    if accelerator.is_main_process:
                        checkpoint_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(checkpoint_path)

                        # Save transformer separately for easier loading
                        transformer_path = os.path.join(checkpoint_path, "transformer")
                        accelerator.unwrap_model(transformer).save_pretrained(transformer_path)

                        if args.use_ema:
                            ema_transformer.save_pretrained(os.path.join(checkpoint_path, "transformer_ema"))

                        logger.info(f"Saved checkpoint to {checkpoint_path}")

                        # Remove old checkpoints
                        checkpoints = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint")]
                        checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))
                        if len(checkpoints) > args.max_checkpoints:
                            for checkpoint in checkpoints[:-args.max_checkpoints]:
                                shutil.rmtree(os.path.join(args.output_dir, checkpoint))

                # Run validation
                if args.val_data_path and global_step % args.validation_steps == 0:
                    run_validation(
                        transformer=ema_transformer if args.use_ema else transformer,
                        vae=vae,
                        text_encoder=text_encoder,
                        image_encoder=image_encoder,
                        tokenizer=tokenizer,
                        scheduler=scheduler,
                        val_data_path=args.val_data_path,
                        output_dir=os.path.join(args.output_dir, f"validation-{global_step}"),
                        accelerator=accelerator,
                        weight_dtype=weight_dtype,
                    )
                    transformer.train()

            if global_step >= max_train_steps:
                break

    # Save final model
    if accelerator.is_main_process:
        transformer_final = accelerator.unwrap_model(transformer)
        transformer_final.save_pretrained(os.path.join(args.output_dir, "transformer_final"))

        if args.use_ema:
            ema_transformer.save_pretrained(os.path.join(args.output_dir, "transformer_final_ema"))

        logger.info(f"Training complete! Final model saved to {args.output_dir}")

    accelerator.end_training()


def run_validation(
    transformer,
    vae,
    text_encoder,
    image_encoder,
    tokenizer,
    scheduler,
    val_data_path,
    output_dir,
    accelerator,
    weight_dtype,
    num_samples=4,
):
    """Run validation on a few samples"""
    logger.info("Running validation...")

    # Create validation pipeline
    pipeline = WanFunInpaintPipeline(
        vae=vae,
        text_encoder=text_encoder,
        image_encoder=image_encoder,
        tokenizer=tokenizer,
        transformer=accelerator.unwrap_model(transformer) if hasattr(transformer, 'module') else transformer,
        scheduler=scheduler,
    )
    pipeline = pipeline.to(accelerator.device, dtype=weight_dtype)
    pipeline.set_progress_bar_config(disable=True)

    # Load validation dataset
    val_dataset = ImageVideoDataset(
        ann_path=val_data_path,
        sample_size=[480, 720],
        sample_n_frames=49,
        sample_stride=3,
    )

    os.makedirs(output_dir, exist_ok=True)

    # Generate samples
    for i in range(min(num_samples, len(val_dataset))):
        sample = val_dataset[i]
        video = sample["pixel_values"].unsqueeze(0).to(accelerator.device, dtype=weight_dtype)
        mask = sample.get("mask", None)
        if mask is not None:
            mask = mask.unsqueeze(0).to(accelerator.device, dtype=weight_dtype)
        text = sample.get("text", "")

        with torch.no_grad():
            output = pipeline(
                prompt=text,
                video=video,
                mask_video=mask,
                num_inference_steps=50,
                guidance_scale=7.5,
            ).frames

        # Save output video
        output_path = os.path.join(output_dir, f"sample_{i}.mp4")
        save_video(output, output_path)

    logger.info(f"Validation complete. Samples saved to {output_dir}")


def save_video(frames, output_path, fps=8):
    """Save video frames to file"""
    import imageio

    # Convert from tensor to numpy
    if isinstance(frames, torch.Tensor):
        frames = frames.cpu().numpy()

    # Normalize to [0, 255]
    frames = ((frames + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    # Save video
    imageio.mimsave(output_path, frames, fps=fps)


if __name__ == "__main__":
    main()
