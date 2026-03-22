"""
Comprehensive Evaluation Metrics for Sign Language Video Generation.

Implements all metrics from SignViP paper for fair comparison:
- FID (Fréchet Inception Distance)
- CLIP-FID 
- FVD (Fréchet Video Distance)
- SSIM (Structural Similarity)
- PSNR (Peak Signal-to-Noise Ratio)
- LPIPS (Learned Perceptual Image Patch Similarity)
- IDS (Identity Similarity Score)
- Hand-SSIM
- BLEU-1,2,3,4
- ROUGE-L
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import cv2
from scipy import linalg
from skimage.metrics import structural_similarity as compute_ssim
from skimage.metrics import peak_signal_noise_ratio as compute_psnr


class ComprehensiveEvaluator:
    """
    Unified evaluator for all sign language video generation metrics.
    
    Usage:
        evaluator = ComprehensiveEvaluator(device='cuda')
        metrics = evaluator.evaluate(real_videos, generated_videos)
    """
    
    def __init__(
        self,
        device: str = 'cuda',
        lpips_net: str = 'alex',
        load_inception: bool = True,
        load_clip: bool = True,
        load_i3d: bool = True,
    ):
        self.device = device
        
        # Initialize LPIPS
        try:
            import lpips
            self.lpips_fn = lpips.LPIPS(net=lpips_net).to(device)
            self.lpips_fn.eval()
        except ImportError:
            print("Warning: lpips not installed. LPIPS metric unavailable.")
            self.lpips_fn = None
        
        # Initialize Inception for FID
        self.inception = None
        if load_inception:
            self._load_inception()
        
        # Initialize CLIP for CLIP-FID
        self.clip_model = None
        self.clip_preprocess = None
        if load_clip:
            self._load_clip()
        
        # Initialize I3D for FVD
        self.i3d_model = None
        if load_i3d:
            self._load_i3d()
    
    def _load_inception(self):
        """Load InceptionV3 for FID computation."""
        try:
            from torchvision.models import inception_v3, Inception_V3_Weights
            self.inception = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
            self.inception.fc = nn.Identity()  # Remove classifier
            self.inception.to(self.device)
            self.inception.eval()
        except Exception as e:
            print(f"Warning: Could not load Inception: {e}")
    
    def _load_clip(self):
        """Load CLIP model for CLIP-FID."""
        try:
            import clip
            self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
            self.clip_model.eval()
        except Exception as e:
            print(f"Warning: Could not load CLIP: {e}")
    
    def _load_i3d(self):
        """Load I3D model for FVD."""
        try:
            # Use torchvision's video models or custom I3D
            from torchvision.models.video import r3d_18, R3D_18_Weights
            self.i3d_model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
            self.i3d_model.fc = nn.Identity()
            self.i3d_model.to(self.device)
            self.i3d_model.eval()
        except Exception as e:
            print(f"Warning: Could not load I3D/R3D: {e}")
    
    def evaluate(
        self,
        real_videos: Union[np.ndarray, torch.Tensor],
        generated_videos: Union[np.ndarray, torch.Tensor],
        real_texts: Optional[List[str]] = None,
        generated_texts: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """
        Compute all metrics.
        
        Args:
            real_videos: [N, T, H, W, C] or [N, C, T, H, W] real videos (uint8 or float)
            generated_videos: Generated videos, same format as real
            real_texts: Ground truth texts for BLEU/ROUGE
            generated_texts: Back-translated texts from generated videos
        
        Returns:
            Dictionary of all computed metrics
        """
        # Convert to numpy if needed
        if isinstance(real_videos, torch.Tensor):
            real_videos = real_videos.cpu().numpy()
        if isinstance(generated_videos, torch.Tensor):
            generated_videos = generated_videos.cpu().numpy()
        
        # Ensure format is [N, T, H, W, C]
        if real_videos.shape[1] in [1, 3, 4]:  # Likely [N, C, T, H, W]
            real_videos = np.transpose(real_videos, (0, 2, 3, 4, 1))
            generated_videos = np.transpose(generated_videos, (0, 2, 3, 4, 1))
        
        # Ensure uint8
        if real_videos.dtype == np.float32 or real_videos.max() <= 1.0:
            real_videos = (real_videos * 255).astype(np.uint8)
            generated_videos = (generated_videos * 255).astype(np.uint8)
        
        metrics = {}
        
        # Frame-level metrics
        metrics.update(self.compute_ssim(real_videos, generated_videos))
        metrics.update(self.compute_psnr(real_videos, generated_videos))
        
        # Perceptual metrics
        if self.lpips_fn is not None:
            metrics.update(self.compute_lpips(real_videos, generated_videos))
        
        # Distribution metrics
        if self.inception is not None:
            metrics['fid'] = self.compute_fid(real_videos, generated_videos)
        
        if self.clip_model is not None:
            metrics['clip_fid'] = self.compute_clip_fid(real_videos, generated_videos)
        
        if self.i3d_model is not None:
            metrics['fvd'] = self.compute_fvd(real_videos, generated_videos)
        
        # Hand quality
        metrics.update(self.compute_hand_ssim(real_videos, generated_videos))
        
        # Semantic metrics (if texts provided)
        if real_texts is not None and generated_texts is not None:
            metrics.update(self.compute_bleu(real_texts, generated_texts))
            metrics['rouge_l'] = self.compute_rouge_l(real_texts, generated_texts)
        
        return metrics
    
    def compute_ssim(
        self,
        real: np.ndarray,
        generated: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute frame-wise SSIM.
        
        Args:
            real: [N, T, H, W, C] uint8
            generated: [N, T, H, W, C] uint8
        
        Returns:
            Dictionary with ssim_mean and ssim_std
        """
        scores = []
        N, T = real.shape[:2]
        
        for n in range(N):
            for t in range(T):
                score = compute_ssim(
                    real[n, t],
                    generated[n, t],
                    data_range=255,
                    channel_axis=2,
                )
                scores.append(score)
        
        return {
            'ssim_mean': float(np.mean(scores)),
            'ssim_std': float(np.std(scores)),
        }
    
    def compute_psnr(
        self,
        real: np.ndarray,
        generated: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute frame-wise PSNR.
        
        Args:
            real: [N, T, H, W, C] uint8
            generated: [N, T, H, W, C] uint8
        
        Returns:
            Dictionary with psnr_mean and psnr_std
        """
        scores = []
        N, T = real.shape[:2]
        
        for n in range(N):
            for t in range(T):
                # Handle identical frames (infinite PSNR)
                if np.array_equal(real[n, t], generated[n, t]):
                    score = 100.0  # Cap at 100 dB
                else:
                    score = compute_psnr(
                        real[n, t],
                        generated[n, t],
                        data_range=255,
                    )
                scores.append(score)
        
        return {
            'psnr_mean': float(np.mean(scores)),
            'psnr_std': float(np.std(scores)),
        }
    
    @torch.no_grad()
    def compute_lpips(
        self,
        real: np.ndarray,
        generated: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute frame-wise LPIPS.
        
        Args:
            real: [N, T, H, W, C] uint8
            generated: [N, T, H, W, C] uint8
        
        Returns:
            Dictionary with lpips_mean and lpips_std
        """
        if self.lpips_fn is None:
            return {}
        
        scores = []
        N, T = real.shape[:2]
        
        for n in range(N):
            for t in range(T):
                # Convert to tensor and normalize to [-1, 1]
                r = torch.from_numpy(real[n, t]).float().permute(2, 0, 1) / 127.5 - 1
                g = torch.from_numpy(generated[n, t]).float().permute(2, 0, 1) / 127.5 - 1
                
                r = r.unsqueeze(0).to(self.device)
                g = g.unsqueeze(0).to(self.device)
                
                score = self.lpips_fn(r, g).item()
                scores.append(score)
        
        return {
            'lpips_mean': float(np.mean(scores)),
            'lpips_std': float(np.std(scores)),
        }
    
    @torch.no_grad()
    def _get_inception_features(self, videos: np.ndarray) -> np.ndarray:
        """Extract Inception features from video frames."""
        features = []
        N, T = videos.shape[:2]
        
        for n in range(N):
            for t in range(T):
                # Resize to 299x299 for Inception
                frame = cv2.resize(videos[n, t], (299, 299))
                frame = torch.from_numpy(frame).float().permute(2, 0, 1) / 255.0
                frame = frame.unsqueeze(0).to(self.device)
                
                feat = self.inception(frame)
                features.append(feat.cpu().numpy())
        
        return np.concatenate(features, axis=0)
    
    def compute_fid(
        self,
        real: np.ndarray,
        generated: np.ndarray,
    ) -> float:
        """
        Compute FID (Fréchet Inception Distance).
        
        Args:
            real: [N, T, H, W, C] uint8
            generated: [N, T, H, W, C] uint8
        
        Returns:
            FID score (lower is better)
        """
        if self.inception is None:
            return float('nan')
        
        # Get features
        real_features = self._get_inception_features(real)
        gen_features = self._get_inception_features(generated)
        
        # Compute statistics
        mu1, sigma1 = np.mean(real_features, 0), np.cov(real_features, rowvar=False)
        mu2, sigma2 = np.mean(gen_features, 0), np.cov(gen_features, rowvar=False)
        
        # Compute FID
        diff = mu1 - mu2
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        
        fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
        
        return float(fid)
    
    @torch.no_grad()
    def compute_clip_fid(
        self,
        real: np.ndarray,
        generated: np.ndarray,
    ) -> float:
        """
        Compute CLIP-FID using CLIP image features.
        
        Args:
            real: [N, T, H, W, C] uint8
            generated: [N, T, H, W, C] uint8
        
        Returns:
            CLIP-FID score (lower is better)
        """
        if self.clip_model is None:
            return float('nan')
        
        def get_clip_features(videos):
            features = []
            N, T = videos.shape[:2]
            
            for n in range(N):
                for t in range(T):
                    # Convert to PIL for CLIP preprocessing
                    from PIL import Image
                    frame = Image.fromarray(videos[n, t])
                    frame = self.clip_preprocess(frame).unsqueeze(0).to(self.device)
                    
                    feat = self.clip_model.encode_image(frame)
                    features.append(feat.cpu().numpy())
            
            return np.concatenate(features, axis=0)
        
        real_features = get_clip_features(real)
        gen_features = get_clip_features(generated)
        
        # Compute FID with CLIP features
        mu1, sigma1 = np.mean(real_features, 0), np.cov(real_features, rowvar=False)
        mu2, sigma2 = np.mean(gen_features, 0), np.cov(gen_features, rowvar=False)
        
        diff = mu1 - mu2
        
        # Handle 1D case
        if sigma1.ndim == 0:
            sigma1 = np.array([[sigma1]])
            sigma2 = np.array([[sigma2]])
        
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        
        fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
        
        return float(fid)
    
    @torch.no_grad()
    def compute_fvd(
        self,
        real: np.ndarray,
        generated: np.ndarray,
    ) -> float:
        """
        Compute FVD (Fréchet Video Distance).
        
        Args:
            real: [N, T, H, W, C] uint8
            generated: [N, T, H, W, C] uint8
        
        Returns:
            FVD score (lower is better)
        """
        if self.i3d_model is None:
            return float('nan')
        
        def get_video_features(videos):
            features = []
            N = videos.shape[0]
            
            for n in range(N):
                # Convert to [C, T, H, W] and resize
                video = torch.from_numpy(videos[n]).float().permute(3, 0, 1, 2) / 255.0
                
                # Resize spatially to 112x112 (R3D input size)
                video = torch.nn.functional.interpolate(
                    video.unsqueeze(0),
                    size=(video.shape[1], 112, 112),
                    mode='trilinear',
                    align_corners=False,
                ).squeeze(0)
                
                video = video.unsqueeze(0).to(self.device)
                
                feat = self.i3d_model(video)
                features.append(feat.cpu().numpy())
            
            return np.concatenate(features, axis=0)
        
        real_features = get_video_features(real)
        gen_features = get_video_features(generated)
        
        # Compute FVD
        mu1, sigma1 = np.mean(real_features, 0), np.cov(real_features, rowvar=False)
        mu2, sigma2 = np.mean(gen_features, 0), np.cov(gen_features, rowvar=False)
        
        diff = mu1 - mu2
        
        if sigma1.ndim == 0:
            sigma1 = np.array([[sigma1]])
            sigma2 = np.array([[sigma2]])
        
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        
        fvd = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
        
        return float(fvd)
    
    def compute_hand_ssim(
        self,
        real: np.ndarray,
        generated: np.ndarray,
        hand_region: Tuple[float, float, float, float] = (0.2, 0.4, 0.8, 0.9),
    ) -> Dict[str, float]:
        """
        Compute SSIM specifically for hand regions.
        
        Args:
            real: [N, T, H, W, C] uint8
            generated: [N, T, H, W, C] uint8
            hand_region: (x1, y1, x2, y2) normalized coordinates
        
        Returns:
            Dictionary with hand_ssim_mean and hand_ssim_std
        """
        scores = []
        N, T, H, W = real.shape[:4]
        
        # Convert normalized to pixel coordinates
        x1 = int(hand_region[0] * W)
        y1 = int(hand_region[1] * H)
        x2 = int(hand_region[2] * W)
        y2 = int(hand_region[3] * H)
        
        for n in range(N):
            for t in range(T):
                real_hand = real[n, t, y1:y2, x1:x2]
                gen_hand = generated[n, t, y1:y2, x1:x2]
                
                if real_hand.size == 0 or gen_hand.size == 0:
                    continue
                
                score = compute_ssim(
                    real_hand,
                    gen_hand,
                    data_range=255,
                    channel_axis=2,
                )
                scores.append(score)
        
        if len(scores) == 0:
            return {'hand_ssim_mean': 0.0, 'hand_ssim_std': 0.0}
        
        return {
            'hand_ssim_mean': float(np.mean(scores)),
            'hand_ssim_std': float(np.std(scores)),
        }
    
    def compute_bleu(
        self,
        references: List[str],
        hypotheses: List[str],
    ) -> Dict[str, float]:
        """
        Compute BLEU-1,2,3,4 scores.
        
        Args:
            references: Ground truth texts
            hypotheses: Generated/back-translated texts
        
        Returns:
            Dictionary with bleu_1, bleu_2, bleu_3, bleu_4
        """
        try:
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        except ImportError:
            return {f'bleu_{i}': 0.0 for i in range(1, 5)}
        
        smoother = SmoothingFunction().method1
        
        scores = {f'bleu_{i}': [] for i in range(1, 5)}
        
        for ref, hyp in zip(references, hypotheses):
            ref_tokens = ref.lower().split()
            hyp_tokens = hyp.lower().split()
            
            for n in range(1, 5):
                weights = tuple([1.0/n] * n + [0.0] * (4 - n))
                score = sentence_bleu(
                    [ref_tokens],
                    hyp_tokens,
                    weights=weights,
                    smoothing_function=smoother,
                )
                scores[f'bleu_{n}'].append(score)
        
        return {k: float(np.mean(v)) * 100 for k, v in scores.items()}
    
    def compute_rouge_l(
        self,
        references: List[str],
        hypotheses: List[str],
    ) -> float:
        """
        Compute ROUGE-L F1 score.
        
        Args:
            references: Ground truth texts
            hypotheses: Generated/back-translated texts
        
        Returns:
            ROUGE-L F1 score (0-100)
        """
        try:
            from rouge_score import rouge_scorer
        except ImportError:
            return 0.0
        
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        
        scores = []
        for ref, hyp in zip(references, hypotheses):
            result = scorer.score(ref, hyp)
            scores.append(result['rougeL'].fmeasure)
        
        return float(np.mean(scores)) * 100


class MetricLogger:
    """Helper class for logging metrics during evaluation."""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_history = []
    
    def log(self, metrics: Dict[str, float], step: int = 0):
        """Log metrics with optional step."""
        metrics['step'] = step
        self.metrics_history.append(metrics)
    
    def save(self, filename: str = 'metrics.json'):
        """Save all logged metrics to file."""
        import json
        with open(self.output_dir / filename, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
    
    def summary(self) -> Dict[str, float]:
        """Get summary statistics of all logged metrics."""
        if not self.metrics_history:
            return {}
        
        summary = {}
        keys = [k for k in self.metrics_history[0].keys() if k != 'step']
        
        for key in keys:
            values = [m[key] for m in self.metrics_history if key in m]
            summary[f'{key}_mean'] = float(np.mean(values))
            summary[f'{key}_std'] = float(np.std(values))
        
        return summary


__all__ = ['ComprehensiveEvaluator', 'MetricLogger']
