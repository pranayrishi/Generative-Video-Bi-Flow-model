"""
Temporal Attention Modules for Video Generation.

Implements temporal self-attention and cross-attention layers
for processing video sequences in the Bi-flow generator.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional
from einops import rearrange
import math


class TemporalSelfAttention(nn.Module):
    """
    Self-attention across the temporal dimension.
    
    Applies attention across frames while keeping spatial dimensions fixed.
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
    
    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        Args:
            x: [B, T, H, W, C] input features
            mask: [B, T, T] optional attention mask
        
        Returns:
            [B, T, H, W, C] output features
        """
        B, T, H, W, C = x.shape
        
        # Reshape: merge spatial dims, keep temporal
        x_flat = rearrange(x, 'b t h w c -> (b h w) t c')
        
        # QKV projection
        qkv = self.qkv(x_flat)
        qkv = rearrange(qkv, 'n t (three heads d) -> three n heads t d', 
                       three=3, heads=self.num_heads)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            # Expand mask for spatial positions
            mask = mask.repeat(H * W, 1, 1).unsqueeze(1)
            attn = attn.masked_fill(mask == 0, float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention
        out = torch.matmul(attn, v)
        out = rearrange(out, 'n heads t d -> n t (heads d)')
        
        # Output projection
        out = self.proj(out)
        out = self.proj_drop(out)
        
        # Reshape back
        out = rearrange(out, '(b h w) t c -> b t h w c', b=B, h=H, w=W)
        
        return x + out


class TemporalCrossAttention(nn.Module):
    """
    Cross-attention with temporal context.
    
    Allows each frame to attend to condition embeddings.
    """
    
    def __init__(
        self,
        dim: int,
        context_dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        
        self.dim = dim
        self.context_dim = context_dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(context_dim, dim * 2, bias=qkv_bias)
        
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
    
    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        """
        Args:
            x: [B, T, H, W, C] input features
            context: [B, L, D] condition embeddings
        
        Returns:
            [B, T, H, W, C] output features
        """
        B, T, H, W, C = x.shape
        L = context.shape[1]
        
        # Flatten spatial
        x_flat = rearrange(x, 'b t h w c -> b (t h w) c')
        
        # Query from input
        q = self.q(x_flat)
        q = rearrange(q, 'b n (heads d) -> b heads n d', heads=self.num_heads)
        
        # Key/Value from context
        kv = self.kv(context)
        kv = rearrange(kv, 'b l (two heads d) -> two b heads l d', 
                      two=2, heads=self.num_heads)
        k, v = kv[0], kv[1]
        
        # Attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b heads n d -> b n (heads d)')
        
        # Output projection
        out = self.proj(out)
        out = self.proj_drop(out)
        
        # Reshape back
        out = rearrange(out, 'b (t h w) c -> b t h w c', t=T, h=H, w=W)
        
        return x + out


class FeedForward(nn.Module):
    """Feed-forward network with GELU activation."""
    
    def __init__(
        self,
        dim: int,
        mult: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


class TemporalTransformerBlock(nn.Module):
    """
    Complete temporal transformer block.
    
    Combines:
    1. Temporal self-attention
    2. Cross-attention with conditions
    3. Feed-forward network
    """
    
    def __init__(
        self,
        dim: int,
        context_dim: int,
        num_heads: int = 8,
        ff_mult: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = TemporalSelfAttention(
            dim=dim,
            num_heads=num_heads,
            attn_drop=dropout,
            proj_drop=dropout,
        )
        
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = TemporalCrossAttention(
            dim=dim,
            context_dim=context_dim,
            num_heads=num_heads,
            attn_drop=dropout,
            proj_drop=dropout,
        )
        
        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim=dim, mult=ff_mult, dropout=dropout)
    
    def forward(
        self,
        x: Tensor,
        context: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            x: [B, T, H, W, C] input features
            context: [B, L, D] condition embeddings
            mask: Optional attention mask
        
        Returns:
            [B, T, H, W, C] output features
        """
        # Self-attention
        x = x + self.self_attn(self.norm1(x), mask)
        
        # Cross-attention
        x = x + self.cross_attn(self.norm2(x), context)
        
        # Feed-forward (apply per-position)
        B, T, H, W, C = x.shape
        x_flat = rearrange(x, 'b t h w c -> b (t h w) c')
        x_flat = self.ff(self.norm3(x_flat))
        x = rearrange(x_flat, 'b (t h w) c -> b t h w c', t=T, h=H, w=W)
        
        return x


class CausalTemporalAttention(nn.Module):
    """
    Causal temporal attention for autoregressive generation.
    
    Each frame can only attend to previous frames.
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        max_frames: int = 32,
    ):
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        
        # Causal mask
        mask = torch.triu(torch.ones(max_frames, max_frames), diagonal=1).bool()
        self.register_buffer('causal_mask', mask)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [B, T, H, W, C] input features
        
        Returns:
            [B, T, H, W, C] output features with causal attention
        """
        B, T, H, W, C = x.shape
        
        # Reshape
        x_flat = rearrange(x, 'b t h w c -> (b h w) t c')
        
        # QKV
        qkv = self.qkv(x_flat)
        qkv = rearrange(qkv, 'n t (three heads d) -> three n heads t d',
                       three=3, heads=self.num_heads)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention with causal mask
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.masked_fill(self.causal_mask[:T, :T], float('-inf'))
        attn = F.softmax(attn, dim=-1)
        
        # Apply attention
        out = torch.matmul(attn, v)
        out = rearrange(out, 'n heads t d -> n t (heads d)')
        out = self.proj(out)
        
        # Reshape back
        out = rearrange(out, '(b h w) t c -> b t h w c', b=B, h=H, w=W)
        
        return x + out


class TemporalPositionalEncoding(nn.Module):
    """
    Learnable temporal positional encoding.
    """
    
    def __init__(self, dim: int, max_frames: int = 32):
        super().__init__()
        
        self.pos_embed = nn.Parameter(torch.randn(1, max_frames, 1, 1, dim) * 0.02)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [B, T, H, W, C] input features
        
        Returns:
            [B, T, H, W, C] features with positional encoding
        """
        T = x.shape[1]
        return x + self.pos_embed[:, :T]


__all__ = [
    'TemporalSelfAttention',
    'TemporalCrossAttention',
    'TemporalTransformerBlock',
    'CausalTemporalAttention',
    'TemporalPositionalEncoding',
    'FeedForward',
]
