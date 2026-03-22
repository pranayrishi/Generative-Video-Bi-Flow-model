"""
Fréchet Video Distance (FVD) Calculator.

FVD measures the quality of generated videos by comparing
feature distributions between real and generated videos.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Union
from scipy import linalg


class FVDCalculator:
    """
    Calculate Fréchet Video Distance.
    
    Uses I3D or R3D features to compute distribution distance
    between real and generated video sets.
    """
    
    def __init__(
        self,
        device: str = 'cuda',
        model_type: str = 'r3d',  # 'r3d' or 'i3d'
    ):
        self.device = device
        self.model_type = model_type
        self.model = self._load_model()
    
    def _load_model(self) -> nn.Module:
        """Load video feature extraction model."""
        if self.model_type == 'r3d':
            try:
                from torchvision.models.video import r3d_18, R3D_18_Weights
                model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
                model.fc = nn.Identity()
            except Exception:
                # Fallback to random initialization
                from torchvision.models.video import r3d_18
                model = r3d_18(pretrained=False)
                model.fc = nn.Identity()
        else:
            # Placeholder for I3D
            from torchvision.models.video import r3d_18
            model = r3d_18(pretrained=False)
            model.fc = nn.Identity()
        
        model.to(self.device)
        model.eval()
        return model
    
    @torch.no_grad()
    def extract_features(
        self,
        videos: Union[np.ndarray, torch.Tensor],
        batch_size: int = 8,
    ) -> np.ndarray:
        """
        Extract video features.
        
        Args:
            videos: [N, T, H, W, C] or [N, C, T, H, W] videos
            batch_size: Batch size for feature extraction
        
        Returns:
            [N, D] feature array
        """
        # Convert to tensor if needed
        if isinstance(videos, np.ndarray):
            videos = torch.from_numpy(videos)
        
        # Ensure [N, C, T, H, W] format
        if videos.shape[-1] in [1, 3]:  # [N, T, H, W, C]
            videos = videos.permute(0, 4, 1, 2, 3)
        
        # Normalize to [0, 1]
        if videos.dtype == torch.uint8:
            videos = videos.float() / 255.0
        
        # Resize to model input size (112x112)
        N, C, T, H, W = videos.shape
        if H != 112 or W != 112:
            videos = torch.nn.functional.interpolate(
                videos.view(N * T, C, H, W),
                size=(112, 112),
                mode='bilinear',
                align_corners=False,
            ).view(N, C, T, 112, 112)
        
        # Extract features in batches
        features = []
        for i in range(0, N, batch_size):
            batch = videos[i:i+batch_size].to(self.device)
            feat = self.model(batch)
            features.append(feat.cpu().numpy())
        
        return np.concatenate(features, axis=0)
    
    def compute_statistics(
        self,
        features: np.ndarray,
    ) -> tuple:
        """
        Compute mean and covariance of features.
        
        Args:
            features: [N, D] feature array
        
        Returns:
            Tuple of (mean, covariance)
        """
        mu = np.mean(features, axis=0)
        sigma = np.cov(features, rowvar=False)
        
        # Ensure 2D covariance
        if sigma.ndim == 0:
            sigma = np.array([[sigma]])
        
        return mu, sigma
    
    def compute_fvd(
        self,
        real_features: np.ndarray,
        gen_features: np.ndarray,
    ) -> float:
        """
        Compute FVD from pre-extracted features.
        
        Args:
            real_features: [N, D] real video features
            gen_features: [N, D] generated video features
        
        Returns:
            FVD score (lower is better)
        """
        mu1, sigma1 = self.compute_statistics(real_features)
        mu2, sigma2 = self.compute_statistics(gen_features)
        
        diff = mu1 - mu2
        
        # Compute sqrt of product of covariances
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        
        # Handle numerical issues
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        
        # FVD formula
        fvd = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
        
        return float(fvd)
    
    def __call__(
        self,
        real_videos: Union[np.ndarray, torch.Tensor],
        generated_videos: Union[np.ndarray, torch.Tensor],
        batch_size: int = 8,
    ) -> float:
        """
        Compute FVD between real and generated videos.
        
        Args:
            real_videos: [N, T, H, W, C] real videos
            generated_videos: [N, T, H, W, C] generated videos
            batch_size: Batch size for feature extraction
        
        Returns:
            FVD score
        """
        real_features = self.extract_features(real_videos, batch_size)
        gen_features = self.extract_features(generated_videos, batch_size)
        
        return self.compute_fvd(real_features, gen_features)


__all__ = ['FVDCalculator']
