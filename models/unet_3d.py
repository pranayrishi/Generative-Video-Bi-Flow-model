"""
3D U-Net for Video Generation.

Simplified 3D U-Net architecture for the Bi-flow generator.
Based on AnimateDiff/SVD architectures but adapted for the bilinear flow objective.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, List
from einops import rearrange
import math


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal embeddings for timestep conditioning."""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, t: Tensor) -> Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class ResnetBlock3D(nn.Module):
    """3D Residual block with time embedding."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        groups: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.norm1 = nn.GroupNorm(min(groups, in_channels), in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        
        self.temb_proj = nn.Linear(temb_channels, out_channels)
        
        self.norm2 = nn.GroupNorm(min(groups, out_channels), out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        
        if in_channels != out_channels:
            self.skip = nn.Conv3d(in_channels, out_channels, 1)
        else:
            self.skip = nn.Identity()
    
    def forward(self, x: Tensor, temb: Tensor) -> Tensor:
        h = x
        
        h = self.norm1(h)
        h = F.silu(h)
        h = self.conv1(h)
        
        # Add time embedding
        h = h + self.temb_proj(F.silu(temb))[:, :, None, None, None]
        
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        
        return h + self.skip(x)


class SpatialAttention(nn.Module):
    """Self-attention over spatial dimensions."""
    
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.norm = nn.GroupNorm(32, dim)
        self.qkv = nn.Conv1d(dim, dim * 3, 1)
        self.proj = nn.Conv1d(dim, dim, 1)
    
    def forward(self, x: Tensor) -> Tensor:
        B, C, T, H, W = x.shape
        
        # Process each frame
        x_flat = rearrange(x, 'b c t h w -> (b t) c (h w)')
        
        x_norm = self.norm(rearrange(x, 'b c t h w -> (b t) c (h w)'))
        
        qkv = self.qkv(x_norm)
        q, k, v = qkv.chunk(3, dim=1)
        
        q = rearrange(q, 'b (heads d) n -> b heads n d', heads=self.num_heads)
        k = rearrange(k, 'b (heads d) n -> b heads n d', heads=self.num_heads)
        v = rearrange(v, 'b (heads d) n -> b heads n d', heads=self.num_heads)
        
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b heads n d -> b (heads d) n')
        out = self.proj(out)
        
        out = rearrange(out, '(b t) c (h w) -> b c t h w', b=B, t=T, h=H, w=W)
        
        return x + out


class TemporalAttention3D(nn.Module):
    """Self-attention over temporal dimension."""
    
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.norm = nn.GroupNorm(32, dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
    
    def forward(self, x: Tensor) -> Tensor:
        B, C, T, H, W = x.shape
        
        # Rearrange for temporal attention
        x_flat = rearrange(x, 'b c t h w -> (b h w) t c')
        x_norm = rearrange(self.norm(x), 'b c t h w -> (b h w) t c')
        
        qkv = self.qkv(x_norm)
        q, k, v = qkv.chunk(3, dim=-1)
        
        q = rearrange(q, 'b t (heads d) -> b heads t d', heads=self.num_heads)
        k = rearrange(k, 'b t (heads d) -> b heads t d', heads=self.num_heads)
        v = rearrange(v, 'b t (heads d) -> b heads t d', heads=self.num_heads)
        
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b heads t d -> b t (heads d)')
        out = self.proj(out)
        
        out = rearrange(out, '(b h w) t c -> b c t h w', b=B, h=H, w=W)
        
        return x + out


class CrossAttention3D(nn.Module):
    """Cross-attention for condition injection."""
    
    def __init__(self, dim: int, context_dim: int, num_heads: int = 8):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.norm = nn.GroupNorm(32, dim)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(context_dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
    
    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        B, C, T, H, W = x.shape
        
        # Flatten spatial and temporal
        x_flat = rearrange(x, 'b c t h w -> b (t h w) c')
        x_norm = rearrange(self.norm(x), 'b c t h w -> b (t h w) c')
        
        q = self.q(x_norm)
        kv = self.kv(context)
        k, v = kv.chunk(2, dim=-1)
        
        q = rearrange(q, 'b n (heads d) -> b heads n d', heads=self.num_heads)
        k = rearrange(k, 'b l (heads d) -> b heads l d', heads=self.num_heads)
        v = rearrange(v, 'b l (heads d) -> b heads l d', heads=self.num_heads)
        
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b heads n d -> b n (heads d)')
        out = self.proj(out)
        
        out = rearrange(out, 'b (t h w) c -> b c t h w', t=T, h=H, w=W)
        
        return x + out


class DownBlock3D(nn.Module):
    """Downsampling block."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        context_dim: int,
        num_layers: int = 2,
        downsample: bool = True,
    ):
        super().__init__()
        
        self.resnets = nn.ModuleList()
        self.spatial_attns = nn.ModuleList()
        self.temporal_attns = nn.ModuleList()
        self.cross_attns = nn.ModuleList()
        
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else out_channels
            self.resnets.append(ResnetBlock3D(in_ch, out_channels, temb_channels))
            self.spatial_attns.append(SpatialAttention(out_channels))
            self.temporal_attns.append(TemporalAttention3D(out_channels))
            self.cross_attns.append(CrossAttention3D(out_channels, context_dim))
        
        self.downsample = None
        if downsample:
            self.downsample = nn.Conv3d(
                out_channels, out_channels,
                kernel_size=3, stride=(1, 2, 2), padding=1
            )
    
    def forward(
        self, x: Tensor, temb: Tensor, context: Tensor
    ) -> Tuple[Tensor, List[Tensor]]:
        outputs = []
        
        for resnet, spatial, temporal, cross in zip(
            self.resnets, self.spatial_attns, self.temporal_attns, self.cross_attns
        ):
            x = resnet(x, temb)
            x = spatial(x)
            x = temporal(x)
            x = cross(x, context)
            outputs.append(x)
        
        if self.downsample is not None:
            x = self.downsample(x)
            outputs.append(x)
        
        return x, outputs


class UpBlock3D(nn.Module):
    """Upsampling block."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        prev_channels: int,
        temb_channels: int,
        context_dim: int,
        num_layers: int = 2,
        upsample: bool = True,
    ):
        super().__init__()
        
        self.resnets = nn.ModuleList()
        self.spatial_attns = nn.ModuleList()
        self.temporal_attns = nn.ModuleList()
        self.cross_attns = nn.ModuleList()
        
        for i in range(num_layers):
            skip_ch = prev_channels if i == 0 else out_channels
            in_ch = in_channels if i == 0 else out_channels
            self.resnets.append(ResnetBlock3D(in_ch + skip_ch, out_channels, temb_channels))
            self.spatial_attns.append(SpatialAttention(out_channels))
            self.temporal_attns.append(TemporalAttention3D(out_channels))
            self.cross_attns.append(CrossAttention3D(out_channels, context_dim))
        
        self.upsample = None
        if upsample:
            self.upsample = nn.Sequential(
                nn.Upsample(scale_factor=(1, 2, 2), mode='nearest'),
                nn.Conv3d(out_channels, out_channels, 3, padding=1),
            )
    
    def forward(
        self, x: Tensor, skip_connections: List[Tensor], temb: Tensor, context: Tensor
    ) -> Tensor:
        for resnet, spatial, temporal, cross in zip(
            self.resnets, self.spatial_attns, self.temporal_attns, self.cross_attns
        ):
            skip = skip_connections.pop()
            x = torch.cat([x, skip], dim=1)
            x = resnet(x, temb)
            x = spatial(x)
            x = temporal(x)
            x = cross(x, context)
        
        if self.upsample is not None:
            x = self.upsample(x)
        
        return x


class MidBlock3D(nn.Module):
    """Middle block."""
    
    def __init__(
        self,
        channels: int,
        temb_channels: int,
        context_dim: int,
    ):
        super().__init__()
        
        self.resnet1 = ResnetBlock3D(channels, channels, temb_channels)
        self.spatial_attn = SpatialAttention(channels)
        self.temporal_attn = TemporalAttention3D(channels)
        self.cross_attn = CrossAttention3D(channels, context_dim)
        self.resnet2 = ResnetBlock3D(channels, channels, temb_channels)
    
    def forward(self, x: Tensor, temb: Tensor, context: Tensor) -> Tensor:
        x = self.resnet1(x, temb)
        x = self.spatial_attn(x)
        x = self.temporal_attn(x)
        x = self.cross_attn(x, context)
        x = self.resnet2(x, temb)
        return x


class UNet3DConditionModel(nn.Module):
    """
    Complete 3D U-Net for video generation.
    
    Features:
    - Spatial and temporal attention at each level
    - Cross-attention for condition injection
    - Time and noise level conditioning
    """
    
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        block_channels: Tuple[int, ...] = (320, 640, 1280, 1280),
        layers_per_block: int = 2,
        context_dim: int = 768,
    ):
        super().__init__()
        
        # Time embedding
        time_dim = block_channels[0] * 4
        self.time_embed = nn.Sequential(
            SinusoidalEmbedding(block_channels[0]),
            nn.Linear(block_channels[0], time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        
        # Noise level embedding
        self.noise_embed = nn.Sequential(
            SinusoidalEmbedding(block_channels[0]),
            nn.Linear(block_channels[0], time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        
        # Input conv
        self.conv_in = nn.Conv3d(in_channels, block_channels[0], 3, padding=1)
        
        # Down blocks
        self.down_blocks = nn.ModuleList()
        out_ch = block_channels[0]
        for i, ch in enumerate(block_channels):
            is_last = i == len(block_channels) - 1
            self.down_blocks.append(
                DownBlock3D(
                    in_channels=out_ch,
                    out_channels=ch,
                    temb_channels=time_dim,
                    context_dim=context_dim,
                    num_layers=layers_per_block,
                    downsample=not is_last,
                )
            )
            out_ch = ch
        
        # Mid block
        self.mid_block = MidBlock3D(
            channels=block_channels[-1],
            temb_channels=time_dim,
            context_dim=context_dim,
        )
        
        # Up blocks
        self.up_blocks = nn.ModuleList()
        reversed_channels = list(reversed(block_channels))
        out_ch = reversed_channels[0]
        for i, ch in enumerate(reversed_channels):
            is_last = i == len(reversed_channels) - 1
            prev_ch = reversed_channels[i - 1] if i > 0 else reversed_channels[0]
            self.up_blocks.append(
                UpBlock3D(
                    in_channels=out_ch,
                    out_channels=ch,
                    prev_channels=prev_ch,
                    temb_channels=time_dim,
                    context_dim=context_dim,
                    num_layers=layers_per_block,
                    upsample=not is_last,
                )
            )
            out_ch = ch
        
        # Output
        self.norm_out = nn.GroupNorm(32, block_channels[0])
        self.conv_out = nn.Conv3d(block_channels[0], out_channels, 3, padding=1)
    
    def forward(
        self,
        x: Tensor,
        t: Tensor,
        alpha: Tensor,
        context: Tensor,
    ) -> Tensor:
        """
        Args:
            x: [B, C, T, H, W] input latent
            t: [B] time values
            alpha: [B] noise level values
            context: [B, L, D] condition embeddings
        
        Returns:
            [B, C, T, H, W] output
        """
        # Embeddings
        temb = self.time_embed(t) + self.noise_embed(alpha)
        
        # Input
        h = self.conv_in(x)
        
        # Down
        skip_connections = [h]
        for down_block in self.down_blocks:
            h, skips = down_block(h, temb, context)
            skip_connections.extend(skips)
        
        # Mid
        h = self.mid_block(h, temb, context)
        
        # Up
        for up_block in self.up_blocks:
            h = up_block(h, skip_connections, temb, context)
        
        # Output
        h = self.norm_out(h)
        h = F.silu(h)
        h = self.conv_out(h)
        
        return h


__all__ = ['UNet3DConditionModel']
