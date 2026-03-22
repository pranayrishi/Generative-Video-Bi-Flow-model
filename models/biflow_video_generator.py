"""
BiflowVideoGenerator: Neural ODE Flow for Sign Language Video Generation.

This module replaces the diffusion-based video generation in SignViP with
the Bi-flow neural ODE formulation from "Generative Video Bi-flow" (ICCV 2025).

Key Features:
1. Models video dynamics as continuous ODE: dx/dt = v(x, t)
2. Bilinear objective: forward mapping + error correction
3. Bidirectional generation: forward OR backward in time
4. Fewer inference steps: 4-8 vs 50-1000 for diffusion

Reference: https://arxiv.org/abs/2503.06364
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, Dict, Any, List
from einops import rearrange, repeat
import math

try:
    from torchdiffeq import odeint
    TORCHDIFFEQ_AVAILABLE = True
except ImportError:
    TORCHDIFFEQ_AVAILABLE = False
    print("Warning: torchdiffeq not available. Install with: pip install torchdiffeq")


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for time/noise conditioning."""
    
    def __init__(self, dim: int, max_period: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
    
    def forward(self, time: Tensor) -> Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(self.max_period) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        return embeddings


class ResBlock3D(nn.Module):
    """3D Residual block with time/condition embedding."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        
        self.time_emb_proj = nn.Linear(temb_channels, out_channels)
        
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        
        if in_channels != out_channels:
            self.skip_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip_conv = nn.Identity()
    
    def forward(self, x: Tensor, temb: Tensor) -> Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        
        # Add time embedding
        temb = self.time_emb_proj(F.silu(temb))
        h = h + temb[:, :, None, None, None]
        
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        
        return h + self.skip_conv(x)


class TemporalAttention(nn.Module):
    """Self-attention across temporal dimension."""
    
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)
    
    def forward(self, x: Tensor) -> Tensor:
        # x: [B, C, T, H, W]
        B, C, T, H, W = x.shape
        
        # Rearrange for attention: [B*H*W, T, C]
        x_flat = rearrange(x, 'b c t h w -> (b h w) t c')
        x_norm = self.norm(rearrange(x, 'b c t h w -> b c (t h w)')).view(B, C, T, H, W)
        x_norm = rearrange(x_norm, 'b c t h w -> (b h w) t c')
        
        # QKV projection
        qkv = self.qkv(x_norm)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape for multi-head attention
        q = rearrange(q, 'b t (h d) -> b h t d', h=self.num_heads)
        k = rearrange(k, 'b t (h d) -> b h t d', h=self.num_heads)
        v = rearrange(v, 'b t (h d) -> b h t d', h=self.num_heads)
        
        # Attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h t d -> b t (h d)')
        out = self.proj(out)
        
        # Reshape back
        out = rearrange(out, '(b h w) t c -> b c t h w', b=B, h=H, w=W)
        
        return x + out


class CrossAttention(nn.Module):
    """Cross-attention for condition injection."""
    
    def __init__(self, channels: int, context_dim: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.norm = nn.GroupNorm(32, channels)
        self.q = nn.Linear(channels, channels)
        self.kv = nn.Linear(context_dim, channels * 2)
        self.proj = nn.Linear(channels, channels)
    
    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        # x: [B, C, T, H, W], context: [B, L, D]
        B, C, T, H, W = x.shape
        
        # Flatten spatial dimensions
        x_flat = rearrange(x, 'b c t h w -> b (t h w) c')
        x_norm = self.norm(rearrange(x, 'b c t h w -> b c (t h w)')).view(B, C, -1)
        x_norm = rearrange(x_norm, 'b c l -> b l c')
        
        # Query from input, Key/Value from context
        q = self.q(x_norm)
        kv = self.kv(context)
        k, v = kv.chunk(2, dim=-1)
        
        # Multi-head attention
        q = rearrange(q, 'b l (h d) -> b h l d', h=self.num_heads)
        k = rearrange(k, 'b l (h d) -> b h l d', h=self.num_heads)
        v = rearrange(v, 'b l (h d) -> b h l d', h=self.num_heads)
        
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h l d -> b l (h d)')
        out = self.proj(out)
        
        # Reshape back
        out = rearrange(out, 'b (t h w) c -> b c t h w', t=T, h=H, w=W)
        
        return x + out


class DownBlock3D(nn.Module):
    """Downsampling block with residual and attention."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        context_dim: int,
        num_layers: int = 2,
        add_downsample: bool = True,
    ):
        super().__init__()
        
        self.resnets = nn.ModuleList()
        self.temp_attns = nn.ModuleList()
        self.cross_attns = nn.ModuleList()
        
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else out_channels
            self.resnets.append(ResBlock3D(in_ch, out_channels, temb_channels))
            self.temp_attns.append(TemporalAttention(out_channels))
            self.cross_attns.append(CrossAttention(out_channels, context_dim))
        
        self.downsample = None
        if add_downsample:
            self.downsample = nn.Conv3d(
                out_channels, out_channels, 
                kernel_size=3, stride=(1, 2, 2), padding=1
            )
    
    def forward(
        self, x: Tensor, temb: Tensor, context: Tensor
    ) -> Tuple[Tensor, List[Tensor]]:
        output_states = []
        
        for resnet, temp_attn, cross_attn in zip(
            self.resnets, self.temp_attns, self.cross_attns
        ):
            x = resnet(x, temb)
            x = temp_attn(x)
            x = cross_attn(x, context)
            output_states.append(x)
        
        if self.downsample is not None:
            x = self.downsample(x)
            output_states.append(x)
        
        return x, output_states


class UpBlock3D(nn.Module):
    """Upsampling block with residual and attention."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        prev_output_channels: int,
        temb_channels: int,
        context_dim: int,
        num_layers: int = 2,
        add_upsample: bool = True,
    ):
        super().__init__()
        
        self.resnets = nn.ModuleList()
        self.temp_attns = nn.ModuleList()
        self.cross_attns = nn.ModuleList()
        
        for i in range(num_layers):
            res_skip_channels = prev_output_channels if i == 0 else out_channels
            in_ch = in_channels if i == 0 else out_channels
            
            self.resnets.append(
                ResBlock3D(in_ch + res_skip_channels, out_channels, temb_channels)
            )
            self.temp_attns.append(TemporalAttention(out_channels))
            self.cross_attns.append(CrossAttention(out_channels, context_dim))
        
        self.upsample = None
        if add_upsample:
            self.upsample = nn.Sequential(
                nn.Upsample(scale_factor=(1, 2, 2), mode='nearest'),
                nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            )
    
    def forward(
        self, x: Tensor, res_hidden_states: List[Tensor], temb: Tensor, context: Tensor
    ) -> Tensor:
        for resnet, temp_attn, cross_attn in zip(
            self.resnets, self.temp_attns, self.cross_attns
        ):
            res_hidden = res_hidden_states.pop()
            x = torch.cat([x, res_hidden], dim=1)
            x = resnet(x, temb)
            x = temp_attn(x)
            x = cross_attn(x, context)
        
        if self.upsample is not None:
            x = self.upsample(x)
        
        return x


class MidBlock3D(nn.Module):
    """Middle block with self-attention."""
    
    def __init__(
        self,
        channels: int,
        temb_channels: int,
        context_dim: int,
    ):
        super().__init__()
        
        self.resnet1 = ResBlock3D(channels, channels, temb_channels)
        self.temp_attn = TemporalAttention(channels)
        self.cross_attn = CrossAttention(channels, context_dim)
        self.resnet2 = ResBlock3D(channels, channels, temb_channels)
    
    def forward(self, x: Tensor, temb: Tensor, context: Tensor) -> Tensor:
        x = self.resnet1(x, temb)
        x = self.temp_attn(x)
        x = self.cross_attn(x, context)
        x = self.resnet2(x, temb)
        return x


class VelocityDenoiserUNet(nn.Module):
    """
    3D U-Net for predicting velocity and denoiser in Bi-flow.
    
    Architecture follows the structure from AnimateDiff/SVD but adapted
    for the bilinear flow objective.
    """
    
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        block_out_channels: Tuple[int, ...] = (320, 640, 1280, 1280),
        cross_attention_dim: int = 768,
        num_layers_per_block: int = 2,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Time embedding
        time_embed_dim = block_out_channels[0] * 4
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(block_out_channels[0]),
            nn.Linear(block_out_channels[0], time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        
        # Noise level embedding (for alpha in bilinear formulation)
        self.noise_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(block_out_channels[0]),
            nn.Linear(block_out_channels[0], time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        
        # Input convolution
        self.conv_in = nn.Conv3d(in_channels, block_out_channels[0], kernel_size=3, padding=1)
        
        # Down blocks
        self.down_blocks = nn.ModuleList()
        output_channel = block_out_channels[0]
        for i, out_channel in enumerate(block_out_channels):
            is_final_block = i == len(block_out_channels) - 1
            self.down_blocks.append(
                DownBlock3D(
                    in_channels=output_channel,
                    out_channels=out_channel,
                    temb_channels=time_embed_dim,
                    context_dim=cross_attention_dim,
                    num_layers=num_layers_per_block,
                    add_downsample=not is_final_block,
                )
            )
            output_channel = out_channel
        
        # Mid block
        self.mid_block = MidBlock3D(
            channels=block_out_channels[-1],
            temb_channels=time_embed_dim,
            context_dim=cross_attention_dim,
        )
        
        # Up blocks
        self.up_blocks = nn.ModuleList()
        reversed_block_out_channels = list(reversed(block_out_channels))
        output_channel = reversed_block_out_channels[0]
        for i, out_channel in enumerate(reversed_block_out_channels):
            is_final_block = i == len(reversed_block_out_channels) - 1
            prev_output_channel = (
                reversed_block_out_channels[i - 1] if i > 0 else reversed_block_out_channels[0]
            )
            self.up_blocks.append(
                UpBlock3D(
                    in_channels=output_channel,
                    out_channels=out_channel,
                    prev_output_channels=prev_output_channel,
                    temb_channels=time_embed_dim,
                    context_dim=cross_attention_dim,
                    num_layers=num_layers_per_block,
                    add_upsample=not is_final_block,
                )
            )
            output_channel = out_channel
        
        # Output
        self.conv_norm_out = nn.GroupNorm(32, block_out_channels[0])
        self.conv_out = nn.Conv3d(block_out_channels[0], out_channels, kernel_size=3, padding=1)
    
    def forward(
        self,
        x: Tensor,
        t: Tensor,
        alpha: Tensor,
        context: Tensor,
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Input latent [B, C, T, H, W]
            t: Time values [B]
            alpha: Noise level values [B]
            context: Condition embeddings [B, L, D]
        
        Returns:
            Output prediction [B, C, T, H, W]
        """
        # Time + noise embedding
        temb = self.time_embed(t) + self.noise_embed(alpha)
        
        # Input conv
        h = self.conv_in(x)
        
        # Down
        down_block_res_samples = [h]
        for down_block in self.down_blocks:
            h, res_samples = down_block(h, temb, context)
            down_block_res_samples.extend(res_samples)
        
        # Mid
        h = self.mid_block(h, temb, context)
        
        # Up
        for up_block in self.up_blocks:
            res_samples = down_block_res_samples[-len(up_block.resnets):]
            down_block_res_samples = down_block_res_samples[:-len(up_block.resnets)]
            h = up_block(h, res_samples, temb, context)
        
        # Output
        h = self.conv_norm_out(h)
        h = F.silu(h)
        h = self.conv_out(h)
        
        return h


class BiflowVideoGenerator(nn.Module):
    """
    Neural ODE-based video generator for sign language.
    
    This module replaces the diffusion-based generation in SignViP with
    a neural ODE flow approach, providing:
    1. Faster inference (4-8 steps vs 50-1000)
    2. Bidirectional generation capability
    3. Bilinear objective for stable training
    
    The model learns to predict:
    - Velocity field v(x, t): dx/dt for the ODE
    - Denoiser d(x, alpha): error correction for noisy inputs
    """
    
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        block_out_channels: Tuple[int, ...] = (320, 640, 1280, 1280),
        cross_attention_dim: int = 768,
        condition_channels: int = 768,
        num_ode_steps: int = 8,
        inference_noise_level: float = 0.01,
        use_ode_solver: bool = False,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.condition_channels = condition_channels
        self.num_ode_steps = num_ode_steps
        self.inference_noise_level = inference_noise_level
        self.use_ode_solver = use_ode_solver and TORCHDIFFEQ_AVAILABLE
        
        # Velocity network: predicts dx/dt
        self.velocity_net = VelocityDenoiserUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            block_out_channels=block_out_channels,
            cross_attention_dim=cross_attention_dim,
        )
        
        # Denoiser network: predicts noise for correction
        self.denoiser_net = VelocityDenoiserUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            block_out_channels=block_out_channels,
            cross_attention_dim=cross_attention_dim,
        )
        
        # Condition projector (for pose/hand embeddings)
        self.condition_proj = nn.Sequential(
            nn.Linear(condition_channels, cross_attention_dim),
            nn.LayerNorm(cross_attention_dim),
            nn.SiLU(),
            nn.Linear(cross_attention_dim, cross_attention_dim),
        )
    
    def forward_velocity_and_denoiser(
        self,
        x: Tensor,
        t: Tensor,
        alpha: Tensor,
        condition_embedding: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute velocity and denoiser predictions.
        
        Args:
            x: Input latent [B, C, T, H, W]
            t: Time values [B] in [0, 1]
            alpha: Noise level values [B]
            condition_embedding: Condition features [B, L, D]
        
        Returns:
            velocity: Predicted velocity field [B, C, T, H, W]
            denoiser: Predicted denoiser output [B, C, T, H, W]
        """
        # Project conditions
        context = self.condition_proj(condition_embedding)
        
        # Get predictions from both networks
        velocity = self.velocity_net(x, t, alpha, context)
        denoiser = self.denoiser_net(x, t, alpha, context)
        
        return velocity, denoiser
    
    def training_step(
        self,
        x0: Tensor,
        x1: Tensor,
        condition_embedding: Tensor,
    ) -> Dict[str, Tensor]:
        """
        Single training step with bilinear objective.
        
        The bilinear objective from Bi-flow:
        - Sample random t in [0, 1] and alpha in [0, sigma_max]
        - Interpolate: x_t = x0 + t * (x1 - x0)
        - Add noise: x_t_alpha = x_t + alpha * noise
        - Predict velocity v and denoiser d
        - Loss = MSE(v, x1-x0) + MSE(d, noise)
        
        Args:
            x0: Source frame latent [B, C, 1, H, W]
            x1: Target frame latent [B, C, 1, H, W]
            condition_embedding: Condition features [B, L, D]
        
        Returns:
            Dictionary with loss values
        """
        batch_size = x0.shape[0]
        device = x0.device
        
        # Sample random time and noise level
        t = torch.rand(batch_size, device=device)
        alpha = torch.rand(batch_size, device=device) * 0.1  # Small noise level
        noise = torch.randn_like(x0)
        
        # Bilinear interpolation
        t_expand = t.view(-1, 1, 1, 1, 1)
        alpha_expand = alpha.view(-1, 1, 1, 1, 1)
        
        x_t = x0 + t_expand * (x1 - x0)
        x_t_alpha = x_t + alpha_expand * noise
        
        # Forward pass
        v_pred, d_pred = self.forward_velocity_and_denoiser(
            x_t_alpha, t, alpha, condition_embedding
        )
        
        # Compute losses
        target_v = x1 - x0
        velocity_loss = F.mse_loss(v_pred, target_v)
        denoiser_loss = F.mse_loss(d_pred, noise)
        
        total_loss = velocity_loss + denoiser_loss
        
        return {
            'loss': total_loss,
            'velocity_loss': velocity_loss.detach(),
            'denoiser_loss': denoiser_loss.detach(),
        }
    
    def _euler_step(
        self,
        x: Tensor,
        t_start: float,
        t_end: float,
        alpha_start: float,
        alpha_end: float,
        condition_embedding: Tensor,
        num_steps: int,
    ) -> Tensor:
        """Euler ODE solver for generation."""
        device = x.device
        batch_size = x.shape[0]
        
        dt = (t_end - t_start) / num_steps
        da = (alpha_end - alpha_start) / num_steps
        
        x_k = x.clone()
        
        for step in range(num_steps):
            t_k = t_start + step * dt
            a_k = alpha_start + step * da
            
            t_tensor = torch.full((batch_size,), t_k, device=device)
            a_tensor = torch.full((batch_size,), a_k, device=device)
            
            v, d = self.forward_velocity_and_denoiser(
                x_k, t_tensor, a_tensor, condition_embedding
            )
            
            # ODE step: dx = (t_end - t_start) * v + (alpha_end - alpha_start) * d
            dx = (t_end - t_start) * v + (alpha_end - alpha_start) * d
            x_k = x_k + dx / num_steps
        
        return x_k
    
    @torch.no_grad()
    def generate_next_frame(
        self,
        x0: Tensor,
        condition_embedding: Tensor,
        num_steps: Optional[int] = None,
        noise_level: Optional[float] = None,
    ) -> Tensor:
        """
        Generate next frame from current frame using ODE solver.
        
        Args:
            x0: Current frame latent [B, C, 1, H, W]
            condition_embedding: Condition features [B, L, D]
            num_steps: Number of ODE steps (default: self.num_ode_steps)
            noise_level: Initial noise level (default: self.inference_noise_level)
        
        Returns:
            Next frame latent [B, C, 1, H, W]
        """
        if num_steps is None:
            num_steps = self.num_ode_steps
        if noise_level is None:
            noise_level = self.inference_noise_level
        
        # Add initial noise
        noise = torch.randn_like(x0)
        x_noisy = x0 + noise_level * noise
        
        # ODE integration from t=0 to t=1, alpha=noise_level to alpha=0
        x1 = self._euler_step(
            x_noisy,
            t_start=0.0,
            t_end=1.0,
            alpha_start=noise_level,
            alpha_end=0.0,
            condition_embedding=condition_embedding,
            num_steps=num_steps,
        )
        
        return x1
    
    @torch.no_grad()
    def generate_video(
        self,
        reference_latent: Tensor,
        condition_embeddings: Tensor,
        num_frames: int = 24,
        num_steps: Optional[int] = None,
        noise_level: Optional[float] = None,
    ) -> Tensor:
        """
        Generate full video autoregressively from reference frame.
        
        Args:
            reference_latent: First frame latent [B, C, 1, H, W]
            condition_embeddings: Per-frame condition features [B, T, L, D]
            num_frames: Number of frames to generate
            num_steps: ODE steps per frame
            noise_level: Initial noise level
        
        Returns:
            Generated video latent [B, C, T, H, W]
        """
        frames = [reference_latent]
        current = reference_latent
        
        for f in range(1, num_frames):
            # Get condition for this frame
            if condition_embeddings.dim() == 4:
                cond = condition_embeddings[:, f:f+1, :, :]
                cond = cond.squeeze(1)  # [B, L, D]
            else:
                cond = condition_embeddings
            
            # Generate next frame
            next_frame = self.generate_next_frame(
                current, cond, num_steps, noise_level
            )
            frames.append(next_frame)
            current = next_frame
        
        # Concatenate along temporal dimension
        video = torch.cat(frames, dim=2)  # [B, C, T, H, W]
        
        return video
    
    @torch.no_grad()
    def generate_video_bidirectional(
        self,
        reference_latent: Tensor,
        condition_embeddings: Tensor,
        reference_frame_idx: int,
        num_frames: int = 24,
        num_steps: Optional[int] = None,
    ) -> Tensor:
        """
        Generate video bidirectionally from reference frame.
        
        This is a key advantage of Bi-flow: can generate both forward
        and backward from a reference frame in the middle.
        
        Args:
            reference_latent: Reference frame latent [B, C, 1, H, W]
            condition_embeddings: Per-frame conditions [B, T, L, D]
            reference_frame_idx: Index of reference frame in sequence
            num_frames: Total number of frames
            num_steps: ODE steps per frame
        
        Returns:
            Generated video latent [B, C, T, H, W]
        """
        frames = {reference_frame_idx: reference_latent}
        
        # Generate forward frames
        current = reference_latent
        for f in range(reference_frame_idx + 1, num_frames):
            cond = condition_embeddings[:, f, :, :] if condition_embeddings.dim() == 4 else condition_embeddings
            next_frame = self.generate_next_frame(current, cond, num_steps)
            frames[f] = next_frame
            current = next_frame
        
        # Generate backward frames (reverse ODE)
        current = reference_latent
        for f in range(reference_frame_idx - 1, -1, -1):
            cond = condition_embeddings[:, f, :, :] if condition_embeddings.dim() == 4 else condition_embeddings
            # For backward, we reverse the ODE direction
            prev_frame = self._euler_step(
                current + self.inference_noise_level * torch.randn_like(current),
                t_start=1.0,
                t_end=0.0,
                alpha_start=self.inference_noise_level,
                alpha_end=0.0,
                condition_embedding=cond,
                num_steps=num_steps or self.num_ode_steps,
            )
            frames[f] = prev_frame
            current = prev_frame
        
        # Assemble video
        video = torch.cat([frames[i] for i in range(num_frames)], dim=2)
        
        return video


__all__ = ['BiflowVideoGenerator', 'VelocityDenoiserUNet']
