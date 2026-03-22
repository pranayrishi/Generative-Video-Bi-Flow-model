"""
Training script for Bi-flow Sign Language Video Generator.

Trains the neural ODE-based video generator that replaces
diffusion in SignViP.

Usage:
    python train_biflow.py --config configs/biflow_RWTH.yaml
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast

from omegaconf import OmegaConf
from tqdm import tqdm
import numpy as np

# Try to import optional dependencies
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    from accelerate import Accelerator
    ACCELERATE_AVAILABLE = True
except ImportError:
    ACCELERATE_AVAILABLE = False

# Local imports
from models.biflow_video_generator import BiflowVideoGenerator
from models.condition_encoder import MultiConditionEncoder
from data.dataset import SignLanguageDataModule, create_dummy_dataset


class EMAModel:
    """Exponential Moving Average for model weights."""
    
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = (
                    self.decay * self.shadow[name] + (1 - self.decay) * param.data
                )
    
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


class BiflowTrainer:
    """
    Trainer for Bi-flow Sign Language Video Generator.
    
    Handles:
    - Training loop with bilinear objective
    - Validation
    - Checkpointing
    - Logging (WandB/TensorBoard)
    """
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.hardware.device)
        
        # Set seed
        torch.manual_seed(config.hardware.seed)
        np.random.seed(config.hardware.seed)
        
        # Create output directory
        self.output_dir = Path(config.training.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config
        OmegaConf.save(config, self.output_dir / 'config.yaml')
        
        # Initialize models
        self._init_models()
        
        # Initialize data
        self._init_data()
        
        # Initialize optimizer and scheduler
        self._init_optimizer()
        
        # Initialize logging
        self._init_logging()
        
        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float('inf')
    
    def _init_models(self):
        """Initialize all models."""
        cfg = self.config.model
        
        # VAE for encoding/decoding
        try:
            from diffusers import AutoencoderKL
            self.vae = AutoencoderKL.from_pretrained(cfg.vae_path)
            self.vae.requires_grad_(False)
            self.vae.to(self.device)
            self.vae.eval()
        except Exception as e:
            print(f"Warning: Could not load VAE: {e}")
            print("Using identity encoder for testing.")
            self.vae = None
        
        # Bi-flow generator
        self.biflow = BiflowVideoGenerator(
            in_channels=cfg.latent_channels,
            out_channels=cfg.latent_channels,
            block_out_channels=tuple(cfg.block_out_channels),
            cross_attention_dim=cfg.cross_attention_dim,
            condition_channels=cfg.condition_dim,
            num_ode_steps=cfg.num_ode_steps,
            inference_noise_level=cfg.inference_noise_level,
        ).to(self.device)
        
        # Condition encoder
        self.condition_encoder = MultiConditionEncoder(
            pose_keypoints=cfg.pose_keypoints,
            hand_keypoints=cfg.hand_keypoints,
            hidden_dim=cfg.condition_hidden_dim,
            output_dim=cfg.condition_dim,
            num_layers=cfg.condition_num_layers,
            use_text=True,
            use_reference=True,
        ).to(self.device)
        
        # EMA
        if self.config.training.use_ema:
            self.ema = EMAModel(self.biflow, self.config.training.ema_decay)
        else:
            self.ema = None
        
        # Print model info
        biflow_params = sum(p.numel() for p in self.biflow.parameters())
        cond_params = sum(p.numel() for p in self.condition_encoder.parameters())
        print(f"Bi-flow parameters: {biflow_params:,}")
        print(f"Condition encoder parameters: {cond_params:,}")
        print(f"Total trainable parameters: {biflow_params + cond_params:,}")
    
    def _init_data(self):
        """Initialize dataloaders."""
        cfg = self.config.data
        
        # Check if data exists, create dummy if not
        data_root = Path(cfg.data_root)
        if not data_root.exists():
            print(f"Data root {data_root} not found. Creating dummy dataset...")
            create_dummy_dataset(str(data_root), num_samples=100)
        
        self.data_module = SignLanguageDataModule(
            data_root=str(data_root),
            dataset_type=cfg.dataset_name.split('-')[0],  # RWTH or How2Sign
            frame_size=cfg.frame_size,
            num_frames=cfg.num_frames,
            batch_size=self.config.training.batch_size,
            num_workers=cfg.num_workers,
        )
        
        self.train_loader = self.data_module.train_dataloader()
        self.val_loader = self.data_module.val_dataloader()
        
        print(f"Train samples: {len(self.data_module.train_dataset)}")
        print(f"Val samples: {len(self.data_module.val_dataset)}")
    
    def _init_optimizer(self):
        """Initialize optimizer and scheduler."""
        cfg = self.config.training
        
        # Combine parameters
        params = list(self.biflow.parameters()) + list(self.condition_encoder.parameters())
        
        self.optimizer = AdamW(
            params,
            lr=cfg.learning_rate,
            betas=(cfg.adam_beta1, cfg.adam_beta2),
            weight_decay=cfg.weight_decay,
            eps=cfg.adam_eps,
        )
        
        # Scheduler
        total_steps = cfg.num_epochs * len(self.train_loader)
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=cfg.min_lr,
        )
        
        # Gradient scaler for mixed precision
        self.scaler = GradScaler() if cfg.mixed_precision == 'fp16' else None
    
    def _init_logging(self):
        """Initialize logging."""
        cfg = self.config.training
        
        if cfg.use_wandb and WANDB_AVAILABLE:
            wandb.init(
                project=cfg.wandb_project,
                name=cfg.experiment_name,
                config=OmegaConf.to_container(self.config),
            )
            self.use_wandb = True
        else:
            self.use_wandb = False
        
        # Local log file
        self.log_file = open(self.output_dir / 'training.log', 'a')
    
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """Encode video to latent space using VAE."""
        if self.vae is None:
            # Identity encoding for testing
            return F.interpolate(video, scale_factor=1/8, mode='trilinear')
        
        B, C, T, H, W = video.shape
        
        # Encode each frame
        latents = []
        for t in range(T):
            frame = video[:, :, t]  # [B, C, H, W]
            latent = self.vae.encode(frame).latent_dist.sample()
            latent = latent * self.config.model.latent_scale_factor
            latents.append(latent)
        
        return torch.stack(latents, dim=2)  # [B, C, T, H, W]
    
    def train_step(self, batch: dict) -> dict:
        """Single training step."""
        video = batch['video'].to(self.device)  # [B, C, T, H, W]
        pose = batch['pose'].to(self.device)    # [B, T, K, 2]
        hands = batch['hands'].to(self.device)  # [B, T, 2, 21, 3]
        
        B, C, T, H, W = video.shape
        
        # Encode video to latent
        with torch.no_grad():
            latent = self.encode_video(video)
        
        # Get condition embeddings
        condition_emb = self.condition_encoder(
            pose=pose,
            hands=hands,
            reference=latent[:, :, 0],  # First frame
        )  # [B, T, D]
        
        # Randomly sample consecutive frame pairs
        t_idx = torch.randint(0, T - 1, (B,), device=self.device)
        
        x0 = torch.stack([latent[b, :, t_idx[b]] for b in range(B)])  # [B, C, H, W]
        x1 = torch.stack([latent[b, :, t_idx[b] + 1] for b in range(B)])
        
        # Add temporal dimension
        x0 = x0.unsqueeze(2)  # [B, C, 1, H, W]
        x1 = x1.unsqueeze(2)
        
        # Get per-frame condition
        cond = torch.stack([condition_emb[b, t_idx[b]] for b in range(B)])  # [B, D]
        cond = cond.unsqueeze(1)  # [B, 1, D]
        
        # Training step
        losses = self.biflow.training_step(x0, x1, cond)
        
        return losses
    
    def train_epoch(self, epoch: int):
        """Train for one epoch."""
        self.biflow.train()
        self.condition_encoder.train()
        
        epoch_losses = {'loss': [], 'velocity_loss': [], 'denoiser_loss': []}
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            # Gradient accumulation
            accumulate = (batch_idx + 1) % self.config.training.gradient_accumulation_steps != 0
            
            with autocast(enabled=self.scaler is not None):
                losses = self.train_step(batch)
                loss = losses['loss'] / self.config.training.gradient_accumulation_steps
            
            # Backward
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Update weights
            if not accumulate:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        list(self.biflow.parameters()) + list(self.condition_encoder.parameters()),
                        self.config.training.max_grad_norm,
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        list(self.biflow.parameters()) + list(self.condition_encoder.parameters()),
                        self.config.training.max_grad_norm,
                    )
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                self.scheduler.step()
                
                if self.ema is not None:
                    self.ema.update()
                
                self.global_step += 1
            
            # Record losses
            for k, v in losses.items():
                epoch_losses[k].append(v.item() if isinstance(v, torch.Tensor) else v)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{np.mean(epoch_losses['loss'][-100:]):.4f}",
                'v_loss': f"{np.mean(epoch_losses['velocity_loss'][-100:]):.4f}",
                'd_loss': f"{np.mean(epoch_losses['denoiser_loss'][-100:]):.4f}",
            })
            
            # Logging
            if self.global_step % self.config.training.log_every == 0:
                self._log_metrics({
                    'train/loss': np.mean(epoch_losses['loss'][-100:]),
                    'train/velocity_loss': np.mean(epoch_losses['velocity_loss'][-100:]),
                    'train/denoiser_loss': np.mean(epoch_losses['denoiser_loss'][-100:]),
                    'train/lr': self.scheduler.get_last_lr()[0],
                })
        
        return {k: np.mean(v) for k, v in epoch_losses.items()}
    
    @torch.no_grad()
    def validate(self) -> dict:
        """Validate model."""
        self.biflow.eval()
        self.condition_encoder.eval()
        
        if self.ema is not None:
            self.ema.apply_shadow()
        
        val_losses = {'loss': [], 'velocity_loss': [], 'denoiser_loss': []}
        
        for batch in tqdm(self.val_loader, desc='Validation'):
            with autocast(enabled=self.scaler is not None):
                losses = self.train_step(batch)
            
            for k, v in losses.items():
                val_losses[k].append(v.item() if isinstance(v, torch.Tensor) else v)
        
        if self.ema is not None:
            self.ema.restore()
        
        return {k: np.mean(v) for k, v in val_losses.items()}
    
    def _log_metrics(self, metrics: dict):
        """Log metrics to WandB and file."""
        if self.use_wandb:
            wandb.log(metrics, step=self.global_step)
        
        log_str = f"Step {self.global_step}: " + ", ".join(
            f"{k}={v:.4f}" for k, v in metrics.items()
        )
        self.log_file.write(log_str + '\n')
        self.log_file.flush()
    
    def save_checkpoint(self, name: str = 'checkpoint'):
        """Save model checkpoint."""
        checkpoint = {
            'biflow': self.biflow.state_dict(),
            'condition_encoder': self.condition_encoder.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
            'config': OmegaConf.to_container(self.config),
        }
        
        if self.ema is not None:
            checkpoint['ema'] = self.ema.shadow
        
        if self.scaler is not None:
            checkpoint['scaler'] = self.scaler.state_dict()
        
        torch.save(checkpoint, self.output_dir / f'{name}.pt')
        print(f"Saved checkpoint: {self.output_dir / f'{name}.pt'}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.biflow.load_state_dict(checkpoint['biflow'])
        self.condition_encoder.load_state_dict(checkpoint['condition_encoder'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.scheduler.load_state_dict(checkpoint['scheduler'])
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        
        if self.ema is not None and 'ema' in checkpoint:
            self.ema.shadow = checkpoint['ema']
        
        if self.scaler is not None and 'scaler' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler'])
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self):
        """Full training loop."""
        print(f"Starting training for {self.config.training.num_epochs} epochs")
        print(f"Output directory: {self.output_dir}")
        
        # Resume if checkpoint exists
        resume_path = self.config.training.resume_from
        if resume_path and Path(resume_path).exists():
            self.load_checkpoint(resume_path)
        
        for epoch in range(self.current_epoch, self.config.training.num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch(epoch)
            print(f"Epoch {epoch} - Train: {train_metrics}")
            
            # Validate
            if (epoch + 1) % self.config.training.val_every == 0:
                val_metrics = self.validate()
                print(f"Epoch {epoch} - Val: {val_metrics}")
                
                self._log_metrics({
                    'val/loss': val_metrics['loss'],
                    'val/velocity_loss': val_metrics['velocity_loss'],
                    'val/denoiser_loss': val_metrics['denoiser_loss'],
                })
                
                # Save best model
                if val_metrics['loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['loss']
                    self.save_checkpoint('best')
            
            # Regular checkpoint
            if (epoch + 1) % self.config.training.save_every == 0:
                self.save_checkpoint(f'epoch_{epoch+1}')
        
        # Save final model
        self.save_checkpoint('final')
        
        if self.use_wandb:
            wandb.finish()
        
        self.log_file.close()
        
        print("Training complete!")


def main():
    parser = argparse.ArgumentParser(description='Train Bi-flow Sign Language Video Generator')
    parser.add_argument('--config', type=str, default='configs/biflow_RWTH.yaml',
                        help='Path to config file')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    args = parser.parse_args()
    
    # Load config
    config = OmegaConf.load(args.config)
    
    # Override resume path if provided
    if args.resume:
        config.training.resume_from = args.resume
    
    # Create trainer and train
    trainer = BiflowTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
