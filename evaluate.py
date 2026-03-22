"""
Evaluation script for sign language video generation models.

Computes all metrics from SignViP paper and generates comparison reports.

Usage:
    python evaluate.py --config configs/biflow_RWTH.yaml --checkpoint checkpoints/biflow/final.pt
"""

import argparse
from pathlib import Path
import json
from typing import Dict, List, Optional
from datetime import datetime

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from omegaconf import OmegaConf

from models.biflow_video_generator import BiflowVideoGenerator
from models.condition_encoder import MultiConditionEncoder
from metrics.comprehensive_metrics import ComprehensiveEvaluator, MetricLogger
from metrics.fvd import FVDCalculator
from metrics.identity_score import IdentityScorer
from data.dataset import SignLanguageDataModule


class ModelEvaluator:
    """
    Comprehensive evaluator for sign language video generation models.
    
    Computes:
    - Video quality metrics (FID, CLIP-FID, FVD, SSIM, PSNR, LPIPS)
    - Identity preservation (IDS)
    - Hand quality (Hand-SSIM)
    - Semantic metrics (BLEU, ROUGE-L via back-translation)
    - Inference speed
    """
    
    def __init__(
        self,
        config,
        checkpoint_path: str,
        output_dir: str,
        device: str = 'cuda',
    ):
        self.config = config
        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load models
        self._load_models(checkpoint_path)
        
        # Load data
        self._load_data()
        
        # Initialize metrics
        self._init_metrics()
    
    def _load_models(self, checkpoint_path: str):
        """Load trained models."""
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
        ).to(self.device)
        
        # Load checkpoint
        if Path(checkpoint_path).exists():
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.biflow.load_state_dict(checkpoint['biflow'])
            self.condition_encoder.load_state_dict(checkpoint['condition_encoder'])
            print(f"Loaded checkpoint from: {checkpoint_path}")
        else:
            print(f"Warning: Checkpoint not found at {checkpoint_path}")
        
        self.biflow.eval()
        self.condition_encoder.eval()
    
    def _load_data(self):
        """Load test data."""
        cfg = self.config.data
        
        self.data_module = SignLanguageDataModule(
            data_root=cfg.data_root,
            dataset_type=cfg.dataset_name.split('-')[0],
            frame_size=cfg.frame_size,
            num_frames=cfg.num_frames,
            batch_size=self.config.evaluation.batch_size,
            num_workers=cfg.num_workers,
        )
        
        self.test_loader = self.data_module.test_dataloader()
        print(f"Test samples: {len(self.data_module.test_dataset)}")
    
    def _init_metrics(self):
        """Initialize metric calculators."""
        self.evaluator = ComprehensiveEvaluator(device=self.device)
        self.fvd_calculator = FVDCalculator(device=self.device)
        self.identity_scorer = IdentityScorer(device=self.device)
        self.metric_logger = MetricLogger(str(self.output_dir))
    
    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent to video."""
        if self.vae is None:
            return F.interpolate(latent, scale_factor=8, mode='trilinear')
        
        B, C, T, H, W = latent.shape
        frames = []
        for t in range(T):
            frame = self.vae.decode(latent[:, :, t] / self.config.model.latent_scale_factor).sample
            frames.append(frame)
        return torch.stack(frames, dim=2)
    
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
    
    @torch.no_grad()
    def generate_samples(
        self,
        batch: dict,
        num_ode_steps: int = 8,
        noise_level: float = 0.01,
    ) -> torch.Tensor:
        """Generate video samples from conditions."""
        video = batch['video'].to(self.device)
        pose = batch['pose'].to(self.device)
        hands = batch['hands'].to(self.device)
        
        B, C, T, H, W = video.shape
        
        # Encode reference frame
        with torch.no_grad():
            latent = self.encode_video(video)
            ref_latent = latent[:, :, 0:1]  # [B, C, 1, H, W]
        
        # Get conditions
        condition_emb = self.condition_encoder(
            pose=pose,
            hands=hands,
            reference=latent[:, :, 0],
        )  # [B, T, D]
        
        # Generate video
        generated_latent = self.biflow.generate_video(
            reference_latent=ref_latent,
            condition_embeddings=condition_emb.unsqueeze(2),  # [B, T, 1, D]
            num_frames=T,
            num_steps=num_ode_steps,
            noise_level=noise_level,
        )
        
        # Decode to video
        generated_video = self.decode_latent(generated_latent)
        
        return generated_video
    
    def evaluate_model(
        self,
        num_samples: Optional[int] = None,
        ode_steps_list: Optional[List[int]] = None,
        noise_levels: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        """
        Run full evaluation.
        
        Args:
            num_samples: Number of samples to evaluate
            ode_steps_list: List of ODE step counts to test
            noise_levels: List of noise levels to test
        
        Returns:
            Dictionary of all computed metrics
        """
        if num_samples is None:
            num_samples = self.config.evaluation.num_samples
        if ode_steps_list is None:
            ode_steps_list = self.config.evaluation.num_ode_steps
        if noise_levels is None:
            noise_levels = self.config.evaluation.noise_levels
        
        all_results = {}
        
        # Evaluate for each ODE step configuration
        for num_steps in ode_steps_list:
            for noise_level in noise_levels:
                config_name = f"steps{num_steps}_noise{noise_level}"
                print(f"\nEvaluating: {config_name}")
                
                results = self._evaluate_configuration(
                    num_samples=num_samples,
                    num_ode_steps=num_steps,
                    noise_level=noise_level,
                )
                
                all_results[config_name] = results
                self.metric_logger.log(results)
        
        # Save results
        self.metric_logger.save('all_metrics.json')
        
        # Find best configuration
        best_config = min(all_results.keys(), key=lambda k: all_results[k].get('fid', float('inf')))
        print(f"\nBest configuration: {best_config}")
        print(f"Best metrics: {all_results[best_config]}")
        
        return all_results
    
    def _evaluate_configuration(
        self,
        num_samples: int,
        num_ode_steps: int,
        noise_level: float,
    ) -> Dict[str, float]:
        """Evaluate a single configuration."""
        real_videos = []
        generated_videos = []
        reference_frames = []
        
        samples_collected = 0
        
        for batch in tqdm(self.test_loader, desc='Generating'):
            if samples_collected >= num_samples:
                break
            
            # Generate samples
            gen_video = self.generate_samples(
                batch,
                num_ode_steps=num_ode_steps,
                noise_level=noise_level,
            )
            
            # Collect videos
            real = batch['video']
            real_videos.append(real.cpu().numpy())
            generated_videos.append(gen_video.cpu().numpy())
            reference_frames.append(real[:, :, 0].cpu().numpy())
            
            samples_collected += real.shape[0]
        
        # Concatenate
        real_videos = np.concatenate(real_videos, axis=0)[:num_samples]
        generated_videos = np.concatenate(generated_videos, axis=0)[:num_samples]
        reference_frames = np.concatenate(reference_frames, axis=0)[:num_samples]
        
        # Convert format: [B, C, T, H, W] -> [B, T, H, W, C]
        real_videos = np.transpose(real_videos, (0, 2, 3, 4, 1))
        generated_videos = np.transpose(generated_videos, (0, 2, 3, 4, 1))
        reference_frames = np.transpose(reference_frames, (0, 2, 3, 1))
        
        # Denormalize to [0, 255]
        real_videos = ((real_videos + 1) * 127.5).clip(0, 255).astype(np.uint8)
        generated_videos = ((generated_videos + 1) * 127.5).clip(0, 255).astype(np.uint8)
        reference_frames = ((reference_frames + 1) * 127.5).clip(0, 255).astype(np.uint8)
        
        # Compute all metrics
        metrics = self.evaluator.evaluate(real_videos, generated_videos)
        
        # Add identity score
        ids_result = self.identity_scorer(reference_frames, generated_videos)
        metrics.update(ids_result)
        
        return metrics
    
    def measure_inference_speed(
        self,
        num_runs: int = 50,
        num_frames: int = 24,
        ode_steps_list: Optional[List[int]] = None,
    ) -> Dict[str, float]:
        """
        Measure inference speed.
        
        Returns:
            Dictionary with timing results
        """
        if ode_steps_list is None:
            ode_steps_list = [4, 8, 16]
        
        timing_results = {}
        
        # Get a sample batch
        batch = next(iter(self.test_loader))
        video = batch['video'][:1].to(self.device)  # Single sample
        pose = batch['pose'][:1].to(self.device)
        hands = batch['hands'][:1].to(self.device)
        
        # Prepare inputs
        with torch.no_grad():
            latent = self.encode_video(video)
            ref_latent = latent[:, :, 0:1]
            condition_emb = self.condition_encoder(
                pose=pose,
                hands=hands,
                reference=latent[:, :, 0],
            )
        
        # Warm-up
        for _ in range(5):
            _ = self.biflow.generate_video(
                reference_latent=ref_latent,
                condition_embeddings=condition_emb.unsqueeze(2),
                num_frames=num_frames,
                num_steps=8,
            )
        
        torch.cuda.synchronize()
        
        # Time each configuration
        for num_steps in ode_steps_list:
            times = []
            
            for _ in range(num_runs):
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                
                start.record()
                _ = self.biflow.generate_video(
                    reference_latent=ref_latent,
                    condition_embeddings=condition_emb.unsqueeze(2),
                    num_frames=num_frames,
                    num_steps=num_steps,
                )
                end.record()
                
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))
            
            avg_time = np.mean(times)
            timing_results[f'steps_{num_steps}'] = {
                'avg_ms': avg_time,
                'fps': 1000 * num_frames / avg_time,
                'std_ms': np.std(times),
            }
            
            print(f"ODE steps={num_steps}: {avg_time:.2f}ms ({1000*num_frames/avg_time:.1f} fps)")
        
        # Save results
        with open(self.output_dir / 'timing_results.json', 'w') as f:
            json.dump(timing_results, f, indent=2)
        
        return timing_results
    
    def generate_visualizations(
        self,
        num_samples: int = 10,
        save_videos: bool = True,
        save_frames: bool = True,
    ):
        """Generate visualization samples."""
        import imageio
        
        viz_dir = self.output_dir / 'visualizations'
        viz_dir.mkdir(exist_ok=True)
        
        samples_saved = 0
        
        for batch in tqdm(self.test_loader, desc='Generating visualizations'):
            if samples_saved >= num_samples:
                break
            
            gen_video = self.generate_samples(batch)
            real_video = batch['video'].to(self.device)
            
            B = gen_video.shape[0]
            
            for b in range(B):
                if samples_saved >= num_samples:
                    break
                
                # Convert to numpy [T, H, W, C]
                gen = gen_video[b].cpu().permute(1, 2, 3, 0).numpy()
                real = real_video[b].cpu().permute(1, 2, 3, 0).numpy()
                
                # Denormalize
                gen = ((gen + 1) * 127.5).clip(0, 255).astype(np.uint8)
                real = ((real + 1) * 127.5).clip(0, 255).astype(np.uint8)
                
                sample_id = batch['sample_id'][b] if 'sample_id' in batch else f'sample_{samples_saved}'
                
                # Save video
                if save_videos:
                    # Side-by-side comparison
                    comparison = np.concatenate([real, gen], axis=2)  # [T, H, W*2, C]
                    imageio.mimwrite(
                        viz_dir / f'{sample_id}_comparison.mp4',
                        comparison,
                        fps=25,
                    )
                
                # Save frames
                if save_frames:
                    frame_dir = viz_dir / sample_id
                    frame_dir.mkdir(exist_ok=True)
                    
                    for t in range(gen.shape[0]):
                        imageio.imwrite(frame_dir / f'gen_{t:03d}.png', gen[t])
                        imageio.imwrite(frame_dir / f'real_{t:03d}.png', real[t])
                
                samples_saved += 1


def main():
    parser = argparse.ArgumentParser(description='Evaluate Bi-flow model')
    parser.add_argument('--config', type=str, default='configs/biflow_RWTH.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--output-dir', type=str, default='results/evaluation')
    parser.add_argument('--num-samples', type=int, default=100)
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--speed-test', action='store_true')
    args = parser.parse_args()
    
    config = OmegaConf.load(args.config)
    
    evaluator = ModelEvaluator(
        config=config,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
    )
    
    # Run evaluation
    results = evaluator.evaluate_model(num_samples=args.num_samples)
    
    # Speed test
    if args.speed_test:
        timing = evaluator.measure_inference_speed()
    
    # Generate visualizations
    if args.visualize:
        evaluator.generate_visualizations()
    
    print("\nEvaluation complete!")
    print(f"Results saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
