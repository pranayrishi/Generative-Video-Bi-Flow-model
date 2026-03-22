"""
Training script for Baseline Diffusion Model (SignViP).

This trains the original diffusion-based video generator for comparison
with the Bi-flow approach.

Usage:
    python train_baseline.py --config configs/biflow_RWTH.yaml
"""

import os
import argparse
from pathlib import Path
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast

from omegaconf import OmegaConf
from tqdm import tqdm
import numpy as np

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from models.condition_encoder import MultiConditionEncoder
from data.dataset import SignLanguageDataModule, create_dummy_dataset


class SimpleDiffusionUNet(nn.Module):
    """
    Simplified diffusion U-Net for baseline comparison.
    
    This is a basic implementation for testing. In practice,
    you would use the full SignViP diffusion model.
    """
    
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        hidden_channels: int = 320,
        context_dim: int = 768,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.context_dim = context_dim
        
        # Time embedding
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        
        # Simple encoder-decoder
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(32, hidden_channels),
            nn.SiLU(),
            nn.Conv3d(hidden_channels, hidden_channels * 2, 3, stride=2, padding=1),
            nn.GroupNorm(32, hidden_channels * 2),
            nn.SiLU(),
        )
        
        self.middle = nn.Sequential(
            nn.Conv3d(hidden_channels * 2, hidden_channels * 2, 3, padding=1),
            nn.GroupNorm(32, hidden_channels * 2),
            nn.SiLU(),
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(hidden_channels * 2, hidden_channels, 4, stride=2, padding=1),
            nn.GroupNorm(32, hidden_channels),
            nn.SiLU(),
            nn.Conv3d(hidden_channels, out_channels, 3, padding=1),
        )
        
        # Condition projection
        self.cond_proj = nn.Linear(context_dim, hidden_channels * 2)
    
    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Noisy input [B, C, T, H, W]
            t: Timestep [B]
            context: Condition embedding [B, L, D]
        
        Returns:
            Predicted noise [B, C, T, H, W]
        """
        # Time embedding
        t_emb = self.time_embed(t.view(-1, 1))  # [B, H]
        
        # Condition embedding
        c_emb = self.cond_proj(context.mean(dim=1))  # [B, H*2]
        
        # Encode
        h = self.encoder(x)
        
        # Add embeddings
        h = h + t_emb[:, :, None, None, None].expand_as(h[:, :t_emb.shape[1]])
        h = h + c_emb[:, :, None, None, None]
        
        # Middle
        h = self.middle(h)
        
        # Decode
        out = self.decoder(h)
        
        return out


class DiffusionScheduler:
    """Simple DDPM scheduler for diffusion training."""
    
    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
    ):
        self.num_timesteps = num_timesteps
        
        # Linear schedule
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
    
    def add_noise(
        self,
        x: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Add noise to samples at timestep t."""
        device = x.device
        sqrt_alpha = self.sqrt_alphas_cumprod[t].to(device)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].to(device)
        
        # Expand for broadcasting
        while sqrt_alpha.dim() < x.dim():
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)
        
        return sqrt_alpha * x + sqrt_one_minus_alpha * noise
    
    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: tuple,
        context: torch.Tensor,
        device: torch.device,
        num_steps: int = 50,
    ) -> torch.Tensor:
        """DDPM sampling."""
        # Start from noise
        x = torch.randn(shape, device=device)
        
        # Sample timesteps
        timesteps = torch.linspace(self.num_timesteps - 1, 0, num_steps).long()
        
        for t in tqdm(timesteps, desc='Sampling'):
            t_batch = torch.full((shape[0],), t, device=device)
            
            # Predict noise
            pred_noise = model(x, t_batch.float() / self.num_timesteps, context)
            
            # DDPM update
            alpha = self.alphas[t].to(device)
            alpha_cumprod = self.alphas_cumprod[t].to(device)
            beta = self.betas[t].to(device)
            
            if t > 0:
                noise = torch.randn_like(x)
            else:
                noise = 0
            
            x = (1 / torch.sqrt(alpha)) * (
                x - (beta / torch.sqrt(1 - alpha_cumprod)) * pred_noise
            ) + torch.sqrt(beta) * noise
        
        return x


class BaselineTrainer:
    """Trainer for baseline diffusion model."""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.hardware.device)
        
        torch.manual_seed(config.hardware.seed)
        np.random.seed(config.hardware.seed)
        
        self.output_dir = Path(config.training.output_dir).parent / 'baseline'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self._init_models()
        self._init_data()
        self._init_optimizer()
        self._init_logging()
        
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float('inf')
    
    def _init_models(self):
        """Initialize models."""
        cfg = self.config.model
        
        # VAE
        try:
            from diffusers import AutoencoderKL
            self.vae = AutoencoderKL.from_pretrained(cfg.vae_path)
            self.vae.requires_grad_(False)
            self.vae.to(self.device)
            self.vae.eval()
        except:
            self.vae = None
        
        # Diffusion model
        self.diffusion_model = SimpleDiffusionUNet(
            in_channels=cfg.latent_channels,
            out_channels=cfg.latent_channels,
            hidden_channels=cfg.block_out_channels[0],
            context_dim=cfg.condition_dim,
        ).to(self.device)
        
        # Scheduler
        self.scheduler = DiffusionScheduler(num_timesteps=1000)
        
        # Condition encoder
        self.condition_encoder = MultiConditionEncoder(
            pose_keypoints=cfg.pose_keypoints,
            hand_keypoints=cfg.hand_keypoints,
            hidden_dim=cfg.condition_hidden_dim,
            output_dim=cfg.condition_dim,
            num_layers=cfg.condition_num_layers,
        ).to(self.device)
        
        params = sum(p.numel() for p in self.diffusion_model.parameters())
        print(f"Diffusion model parameters: {params:,}")
    
    def _init_data(self):
        """Initialize data."""
        cfg = self.config.data
        data_root = Path(cfg.data_root)
        
        if not data_root.exists():
            create_dummy_dataset(str(data_root), num_samples=100)
        
        self.data_module = SignLanguageDataModule(
            data_root=str(data_root),
            dataset_type=cfg.dataset_name.split('-')[0],
            frame_size=cfg.frame_size,
            num_frames=cfg.num_frames,
            batch_size=self.config.training.batch_size,
            num_workers=cfg.num_workers,
        )
        
        self.train_loader = self.data_module.train_dataloader()
        self.val_loader = self.data_module.val_dataloader()
    
    def _init_optimizer(self):
        """Initialize optimizer."""
        cfg = self.config.training
        
        params = list(self.diffusion_model.parameters()) + list(self.condition_encoder.parameters())
        
        self.optimizer = AdamW(
            params,
            lr=cfg.learning_rate,
            betas=(cfg.adam_beta1, cfg.adam_beta2),
            weight_decay=cfg.weight_decay,
        )
        
        total_steps = cfg.num_epochs * len(self.train_loader)
        self.lr_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=cfg.min_lr,
        )
        
        self.scaler = GradScaler() if cfg.mixed_precision == 'fp16' else None
    
    def _init_logging(self):
        """Initialize logging."""
        cfg = self.config.training
        
        if cfg.use_wandb and WANDB_AVAILABLE:
            wandb.init(
                project=cfg.wandb_project,
                name=f"{cfg.experiment_name}_baseline",
                config=OmegaConf.to_container(self.config),
            )
            self.use_wandb = True
        else:
            self.use_wandb = False
    
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """Encode video to latent."""
        if self.vae is None:
            return F.interpolate(video, scale_factor=1/8, mode='trilinear')
        
        B, C, T, H, W = video.shape
        latents = []
        for t in range(T):
            latent = self.vae.encode(video[:, :, t]).latent_dist.sample()
            latent = latent * self.config.model.latent_scale_factor
            latents.append(latent)
        return torch.stack(latents, dim=2)
    
    def train_step(self, batch: dict) -> dict:
        """Single training step."""
        video = batch['video'].to(self.device)
        pose = batch['pose'].to(self.device)
        hands = batch['hands'].to(self.device)
        
        with torch.no_grad():
            latent = self.encode_video(video)
        
        condition_emb = self.condition_encoder(
            pose=pose,
            hands=hands,
            reference=latent[:, :, 0],
        )
        
        # Sample timestep
        B = latent.shape[0]
        t = torch.randint(0, self.scheduler.num_timesteps, (B,), device=self.device)
        
        # Add noise
        noise = torch.randn_like(latent)
        noisy_latent = self.scheduler.add_noise(latent, noise, t)
        
        # Predict noise
        pred_noise = self.diffusion_model(
            noisy_latent,
            t.float() / self.scheduler.num_timesteps,
            condition_emb,
        )
        
        # MSE loss
        loss = F.mse_loss(pred_noise, noise)
        
        return {'loss': loss}
    
    def train_epoch(self, epoch: int) -> dict:
        """Train one epoch."""
        self.diffusion_model.train()
        self.condition_encoder.train()
        
        losses = []
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            with autocast(enabled=self.scaler is not None):
                result = self.train_step(batch)
                loss = result['loss'] / self.config.training.gradient_accumulation_steps
            
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            if (batch_idx + 1) % self.config.training.gradient_accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        list(self.diffusion_model.parameters()) + list(self.condition_encoder.parameters()),
                        self.config.training.max_grad_norm,
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        list(self.diffusion_model.parameters()) + list(self.condition_encoder.parameters()),
                        self.config.training.max_grad_norm,
                    )
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                self.lr_scheduler.step()
                self.global_step += 1
            
            losses.append(result['loss'].item())
            pbar.set_postfix({'loss': f"{np.mean(losses[-100:]):.4f}"})
        
        return {'loss': np.mean(losses)}
    
    @torch.no_grad()
    def validate(self) -> dict:
        """Validate."""
        self.diffusion_model.eval()
        self.condition_encoder.eval()
        
        losses = []
        for batch in tqdm(self.val_loader, desc='Validation'):
            result = self.train_step(batch)
            losses.append(result['loss'].item())
        
        return {'loss': np.mean(losses)}
    
    def save_checkpoint(self, name: str):
        """Save checkpoint."""
        checkpoint = {
            'diffusion_model': self.diffusion_model.state_dict(),
            'condition_encoder': self.condition_encoder.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epoch': self.current_epoch,
            'global_step': self.global_step,
        }
        torch.save(checkpoint, self.output_dir / f'{name}.pt')
    
    def train(self):
        """Full training loop."""
        print(f"Training baseline for {self.config.training.num_epochs} epochs")
        
        for epoch in range(self.config.training.num_epochs):
            self.current_epoch = epoch
            
            train_metrics = self.train_epoch(epoch)
            print(f"Epoch {epoch} - Train loss: {train_metrics['loss']:.4f}")
            
            if (epoch + 1) % self.config.training.val_every == 0:
                val_metrics = self.validate()
                print(f"Epoch {epoch} - Val loss: {val_metrics['loss']:.4f}")
                
                if val_metrics['loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['loss']
                    self.save_checkpoint('best')
            
            if (epoch + 1) % self.config.training.save_every == 0:
                self.save_checkpoint(f'epoch_{epoch+1}')
        
        self.save_checkpoint('final')
        
        if self.use_wandb:
            wandb.finish()
        
        print("Baseline training complete!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/biflow_RWTH.yaml')
    args = parser.parse_args()
    
    config = OmegaConf.load(args.config)
    trainer = BaselineTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
