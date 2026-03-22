"""
Multi-Condition Encoder for Sign Language Video Generation.

Encodes pose and 3D hand conditions following SignViP's approach,
adapted for integration with Bi-flow neural ODE generation.

Conditions:
1. DWPose skeleton (34 keypoints x 2 = 68 channels)
2. HaMeR 3D hands (21 keypoints x 3 x 2 hands = 126 channels)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, Dict, List
from einops import rearrange, repeat
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal sequences."""
    
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: Tensor) -> Tensor:
        return x + self.pe[:, :x.size(1)]


class PoseEncoder(nn.Module):
    """
    Encodes 2D pose keypoints (DWPose format).
    
    Input: [B, T, K, 2] where K=34 keypoints, 2 = (x, y)
    Output: [B, T, D] pose embeddings
    """
    
    def __init__(
        self,
        num_keypoints: int = 34,
        input_dim: int = 2,
        hidden_dim: int = 256,
        output_dim: int = 768,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.num_keypoints = num_keypoints
        
        # Initial projection
        self.input_proj = nn.Linear(num_keypoints * input_dim, hidden_dim)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(hidden_dim)
        
        # Transformer encoder for temporal modeling
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )
    
    def forward(self, pose: Tensor) -> Tensor:
        """
        Args:
            pose: [B, T, K, 2] pose keypoints
        
        Returns:
            [B, T, D] pose embeddings
        """
        B, T, K, _ = pose.shape
        
        # Flatten keypoints
        x = pose.view(B, T, -1)  # [B, T, K*2]
        
        # Project and add positional encoding
        x = self.input_proj(x)
        x = self.pos_encoding(x)
        
        # Temporal modeling
        x = self.transformer(x)
        
        # Output projection
        x = self.output_proj(x)
        
        return x


class Hand3DEncoder(nn.Module):
    """
    Encodes 3D hand keypoints (HaMeR format).
    
    Input: [B, T, 2, 21, 3] where 2=hands, 21=keypoints, 3=(x,y,z)
    Output: [B, T, D] hand embeddings
    """
    
    def __init__(
        self,
        num_keypoints: int = 21,
        num_hands: int = 2,
        input_dim: int = 3,
        hidden_dim: int = 256,
        output_dim: int = 768,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.num_keypoints = num_keypoints
        self.num_hands = num_hands
        
        # Per-hand encoders
        self.left_hand_proj = nn.Linear(num_keypoints * input_dim, hidden_dim)
        self.right_hand_proj = nn.Linear(num_keypoints * input_dim, hidden_dim)
        
        # Combined projection
        self.combine_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(hidden_dim)
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )
    
    def forward(self, hands: Tensor) -> Tensor:
        """
        Args:
            hands: [B, T, 2, 21, 3] 3D hand keypoints
        
        Returns:
            [B, T, D] hand embeddings
        """
        B, T, _, K, _ = hands.shape
        
        # Separate hands and flatten
        left = hands[:, :, 0].view(B, T, -1)   # [B, T, 63]
        right = hands[:, :, 1].view(B, T, -1)  # [B, T, 63]
        
        # Encode each hand
        left_enc = self.left_hand_proj(left)
        right_enc = self.right_hand_proj(right)
        
        # Combine
        x = torch.cat([left_enc, right_enc], dim=-1)
        x = self.combine_proj(x)
        
        # Positional encoding
        x = self.pos_encoding(x)
        
        # Temporal modeling
        x = self.transformer(x)
        
        # Output
        x = self.output_proj(x)
        
        return x


class TextEncoder(nn.Module):
    """
    Encodes text (gloss or translation) using pretrained CLIP.
    
    This is a wrapper that can use various text encoders.
    """
    
    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14",
        output_dim: int = 768,
        max_length: int = 77,
        freeze: bool = True,
    ):
        super().__init__()
        
        self.max_length = max_length
        self.output_dim = output_dim
        
        # Try to load CLIP, fallback to simple embedding
        try:
            from transformers import CLIPTextModel, CLIPTokenizer
            self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
            self.text_model = CLIPTextModel.from_pretrained(model_name)
            
            if freeze:
                for param in self.text_model.parameters():
                    param.requires_grad = False
            
            self.use_clip = True
            
            # Project if needed
            clip_dim = self.text_model.config.hidden_size
            if clip_dim != output_dim:
                self.proj = nn.Linear(clip_dim, output_dim)
            else:
                self.proj = nn.Identity()
                
        except Exception as e:
            print(f"Warning: Could not load CLIP, using simple embedding: {e}")
            self.use_clip = False
            self.embedding = nn.Embedding(30522, output_dim)  # BERT vocab size
            self.proj = nn.Identity()
    
    def forward(self, text: List[str]) -> Tensor:
        """
        Args:
            text: List of text strings
        
        Returns:
            [B, L, D] text embeddings
        """
        device = next(self.parameters()).device
        
        if self.use_clip:
            inputs = self.tokenizer(
                text,
                padding='max_length',
                max_length=self.max_length,
                truncation=True,
                return_tensors='pt',
            ).to(device)
            
            outputs = self.text_model(**inputs)
            embeddings = outputs.last_hidden_state
        else:
            # Simple fallback - just create random embeddings
            B = len(text)
            embeddings = torch.randn(B, self.max_length, self.output_dim, device=device)
        
        return self.proj(embeddings)


class MultiConditionEncoder(nn.Module):
    """
    Unified encoder for all sign language conditions.
    
    Combines:
    1. Pose (DWPose skeleton)
    2. 3D Hands (HaMeR)
    3. Text (CLIP)
    4. Reference frame (VAE encoded)
    
    Following SignViP's multi-condition tokenization approach.
    """
    
    def __init__(
        self,
        pose_keypoints: int = 34,
        hand_keypoints: int = 21,
        hidden_dim: int = 256,
        output_dim: int = 768,
        num_layers: int = 3,
        use_text: bool = True,
        use_reference: bool = True,
    ):
        super().__init__()
        
        self.output_dim = output_dim
        self.use_text = use_text
        self.use_reference = use_reference
        
        # Pose encoder
        self.pose_encoder = PoseEncoder(
            num_keypoints=pose_keypoints,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
        )
        
        # Hand encoder
        self.hand_encoder = Hand3DEncoder(
            num_keypoints=hand_keypoints,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
        )
        
        # Text encoder (optional)
        if use_text:
            self.text_encoder = TextEncoder(output_dim=output_dim)
        
        # Reference frame encoder (projects VAE latent)
        if use_reference:
            self.ref_encoder = nn.Sequential(
                nn.Conv2d(4, hidden_dim, 3, padding=1),
                nn.GroupNorm(8, hidden_dim),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(hidden_dim, output_dim),
            )
        
        # Fusion layer
        num_conditions = 2 + int(use_text) + int(use_reference)
        self.fusion = nn.Sequential(
            nn.Linear(output_dim * num_conditions, output_dim * 2),
            nn.LayerNorm(output_dim * 2),
            nn.SiLU(),
            nn.Linear(output_dim * 2, output_dim),
        )
        
        # Output transformer for sequence modeling
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=output_dim,
            nhead=8,
            dim_feedforward=output_dim * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
        )
        self.output_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
    
    def forward(
        self,
        pose: Optional[Tensor] = None,
        hands: Optional[Tensor] = None,
        text: Optional[List[str]] = None,
        reference: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Encode all conditions into unified embedding.
        
        Args:
            pose: [B, T, K, 2] pose keypoints
            hands: [B, T, 2, 21, 3] 3D hand keypoints
            text: List of text strings (glosses or translations)
            reference: [B, C, H, W] reference frame latent
        
        Returns:
            [B, T, D] unified condition embedding
        """
        embeddings = []
        B = None
        T = None
        device = next(self.parameters()).device
        
        # Encode pose
        if pose is not None:
            B, T = pose.shape[:2]
            pose_emb = self.pose_encoder(pose)  # [B, T, D]
            embeddings.append(pose_emb)
        
        # Encode hands
        if hands is not None:
            if B is None:
                B, T = hands.shape[:2]
            hand_emb = self.hand_encoder(hands)  # [B, T, D]
            embeddings.append(hand_emb)
        
        # Encode text
        if self.use_text and text is not None:
            text_emb = self.text_encoder(text)  # [B, L, D]
            # Pool and expand to match temporal dimension
            text_pooled = text_emb.mean(dim=1, keepdim=True)  # [B, 1, D]
            if T is not None:
                text_pooled = text_pooled.expand(-1, T, -1)  # [B, T, D]
            embeddings.append(text_pooled)
        
        # Encode reference
        if self.use_reference and reference is not None:
            ref_emb = self.ref_encoder(reference)  # [B, D]
            ref_emb = ref_emb.unsqueeze(1)  # [B, 1, D]
            if T is not None:
                ref_emb = ref_emb.expand(-1, T, -1)  # [B, T, D]
            embeddings.append(ref_emb)
        
        # Handle empty case
        if len(embeddings) == 0:
            raise ValueError("At least one condition must be provided")
        
        # Concatenate and fuse
        if len(embeddings) == 1:
            fused = embeddings[0]
        else:
            # Ensure all have same temporal dimension
            concat = torch.cat(embeddings, dim=-1)  # [B, T, D*num_conditions]
            fused = self.fusion(concat)  # [B, T, D]
        
        # Apply output transformer
        output = self.output_transformer(fused)
        
        return output
    
    def encode_per_frame(
        self,
        pose: Tensor,
        hands: Tensor,
        text: Optional[List[str]] = None,
        reference: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Encode conditions and return per-frame embeddings.
        
        Useful for autoregressive generation where each frame
        needs its own condition embedding.
        
        Returns:
            [B, T, L, D] where L is sequence length per frame
        """
        # Get unified embedding
        unified = self.forward(pose, hands, text, reference)  # [B, T, D]
        
        # Expand to have sequence dimension
        # This allows cross-attention in the generator
        output = unified.unsqueeze(2)  # [B, T, 1, D]
        
        # Optionally expand sequence length for richer conditioning
        output = output.expand(-1, -1, 4, -1)  # [B, T, 4, D]
        
        return output


class FSQQuantizer(nn.Module):
    """
    Finite Scalar Quantization (FSQ) for condition tokens.
    
    From SignViP: compresses condition embeddings to discrete tokens
    for efficient storage and translation.
    """
    
    def __init__(
        self,
        dim: int = 768,
        levels: List[int] = [8, 5, 5, 5],  # Product = 1000 codes
    ):
        super().__init__()
        
        self.dim = dim
        self.levels = levels
        self.num_levels = len(levels)
        self.codebook_size = 1
        for l in levels:
            self.codebook_size *= l
        
        # Project to number of levels
        self.proj_down = nn.Linear(dim, self.num_levels)
        self.proj_up = nn.Linear(self.num_levels, dim)
    
    def quantize(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Quantize continuous embeddings to discrete codes.
        
        Args:
            x: [B, T, D] continuous embeddings
        
        Returns:
            codes: [B, T] integer codes
            quantized: [B, T, D] quantized embeddings
        """
        # Project down
        z = self.proj_down(x)  # [B, T, num_levels]
        
        # Apply tanh and scale to level range
        z = torch.tanh(z)
        
        codes_per_level = []
        for i, level in enumerate(self.levels):
            # Scale to [0, level-1]
            scaled = (z[..., i] + 1) / 2 * (level - 1)
            quantized = torch.round(scaled).long().clamp(0, level - 1)
            codes_per_level.append(quantized)
        
        # Combine into single code
        codes = torch.zeros_like(codes_per_level[0])
        multiplier = 1
        for i, c in enumerate(codes_per_level):
            codes = codes + c * multiplier
            multiplier *= self.levels[i]
        
        # Reconstruct quantized values
        z_q = torch.zeros_like(z)
        for i, level in enumerate(self.levels):
            z_q[..., i] = codes_per_level[i].float() / (level - 1) * 2 - 1
        
        # Project back up
        quantized = self.proj_up(z_q)
        
        # Straight-through estimator
        quantized = x + (quantized - x).detach()
        
        return codes, quantized
    
    def decode(self, codes: Tensor) -> Tensor:
        """
        Decode discrete codes back to embeddings.
        
        Args:
            codes: [B, T] integer codes
        
        Returns:
            [B, T, D] decoded embeddings
        """
        # Decompose codes
        z_q = torch.zeros(*codes.shape, self.num_levels, device=codes.device)
        
        remaining = codes.clone()
        for i, level in enumerate(self.levels):
            z_q[..., i] = (remaining % level).float() / (level - 1) * 2 - 1
            remaining = remaining // level
        
        # Project up
        return self.proj_up(z_q)


__all__ = [
    'MultiConditionEncoder',
    'PoseEncoder',
    'Hand3DEncoder',
    'TextEncoder',
    'FSQQuantizer',
]
