#!/usr/bin/env python3
"""
ISEF Research Project: Bi-flow Integration into SignViP
Main entry point for training, evaluation, and comparison.

Usage:
    python main.py train --config configs/biflow_RWTH.yaml
    python main.py train-baseline --config configs/biflow_RWTH.yaml
    python main.py evaluate --checkpoint checkpoints/biflow/final.pt
    python main.py compare --biflow checkpoints/biflow/final.pt --baseline checkpoints/baseline/final.pt
    python main.py demo
"""

import argparse
import sys
from pathlib import Path


def train(args):
    """Train Bi-flow model."""
    from train_biflow import main as train_main
    sys.argv = ['train_biflow.py', '--config', args.config]
    if args.resume:
        sys.argv.extend(['--resume', args.resume])
    train_main()


def train_baseline(args):
    """Train baseline diffusion model."""
    from train_baseline import main as baseline_main
    sys.argv = ['train_baseline.py', '--config', args.config]
    baseline_main()


def evaluate(args):
    """Evaluate trained model."""
    from evaluate import main as eval_main
    sys.argv = ['evaluate.py', '--config', args.config, '--checkpoint', args.checkpoint]
    if args.output_dir:
        sys.argv.extend(['--output-dir', args.output_dir])
    if args.num_samples:
        sys.argv.extend(['--num-samples', str(args.num_samples)])
    if args.visualize:
        sys.argv.append('--visualize')
    if args.speed_test:
        sys.argv.append('--speed-test')
    eval_main()


def compare(args):
    """Compare Bi-flow vs Diffusion."""
    from compare_models import main as compare_main
    sys.argv = [
        'compare_models.py',
        '--config', args.config,
        '--biflow-checkpoint', args.biflow,
        '--baseline-checkpoint', args.baseline,
        '--output-dir', args.output_dir,
    ]
    compare_main()


def demo(args):
    """Run a quick demo of the Bi-flow model."""
    import torch
    import time
    
    print("\n" + "="*60)
    print("ISEF Research: Bi-flow Sign Language Video Generation Demo")
    print("="*60)
    
    # Check CUDA
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Import and create model
    print("\nLoading Bi-flow model...")
    from models.biflow_video_generator import BiflowVideoGenerator
    
    model = BiflowVideoGenerator(
        in_channels=4,
        condition_channels=768,
        num_ode_steps=8,
        inference_noise_level=0.01,
    ).to(device)
    
    params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {params:,}")
    
    # Test training step
    print("\nTesting training step...")
    x0 = torch.randn(2, 4, 1, 32, 32).to(device)
    x1 = torch.randn(2, 4, 1, 32, 32).to(device)
    cond = torch.randn(2, 4, 768).to(device)
    
    losses = model.training_step(x0, x1, cond)
    print(f"  Loss: {losses['loss']:.4f}")
    print(f"  Velocity loss: {losses['velocity_loss']:.4f}")
    print(f"  Denoiser loss: {losses['denoiser_loss']:.4f}")
    
    # Test generation
    print("\nTesting video generation...")
    model.eval()
    
    ref_latent = torch.randn(1, 4, 1, 32, 32).to(device)
    cond = torch.randn(1, 24, 768).to(device)
    
    # Warm-up
    with torch.no_grad():
        _ = model.generate_video(ref_latent, cond, num_frames=8, num_steps=4)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    
    # Time generation
    start = time.time()
    with torch.no_grad():
        generated = model.generate_video(ref_latent, cond, num_frames=24, num_steps=8)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    elapsed = time.time() - start
    
    print(f"  Output shape: {generated.shape}")
    print(f"  Generation time: {elapsed:.2f}s")
    print(f"  Effective FPS: {24 / elapsed:.1f}")
    
    # Speed comparison
    print("\n" + "-"*60)
    print("Speed Comparison (estimated):")
    print("-"*60)
    print(f"{'Model':<20} {'Steps':<10} {'Time':<15} {'Speedup':<10}")
    print("-"*60)
    print(f"{'Diffusion':<20} {'50':<10} {'~10.0s':<15} {'1.0x':<10}")
    print(f"{'Bi-flow':<20} {'8':<10} {f'~{elapsed:.2f}s':<15} {f'{10.0/elapsed:.1f}x':<10}")
    print("-"*60)
    
    print("\n✓ Demo completed successfully!")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(
        description='ISEF Research: Bi-flow Sign Language Video Generation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py demo                              # Quick demo
  python main.py train --config configs/biflow_RWTH.yaml
  python main.py evaluate --checkpoint checkpoints/final.pt
  python main.py compare --biflow biflow.pt --baseline baseline.pt
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train Bi-flow model')
    train_parser.add_argument('--config', type=str, default='configs/biflow_RWTH.yaml')
    train_parser.add_argument('--resume', type=str, default=None)
    
    # Train baseline command
    baseline_parser = subparsers.add_parser('train-baseline', help='Train baseline diffusion')
    baseline_parser.add_argument('--config', type=str, default='configs/biflow_RWTH.yaml')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate model')
    eval_parser.add_argument('--config', type=str, default='configs/biflow_RWTH.yaml')
    eval_parser.add_argument('--checkpoint', type=str, required=True)
    eval_parser.add_argument('--output-dir', type=str, default='results/evaluation')
    eval_parser.add_argument('--num-samples', type=int, default=None)
    eval_parser.add_argument('--visualize', action='store_true')
    eval_parser.add_argument('--speed-test', action='store_true')
    
    # Compare command
    compare_parser = subparsers.add_parser('compare', help='Compare models')
    compare_parser.add_argument('--config', type=str, default='configs/biflow_RWTH.yaml')
    compare_parser.add_argument('--biflow', type=str, required=True)
    compare_parser.add_argument('--baseline', type=str, default='')
    compare_parser.add_argument('--output-dir', type=str, default='results/comparison')
    
    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run quick demo')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train(args)
    elif args.command == 'train-baseline':
        train_baseline(args)
    elif args.command == 'evaluate':
        evaluate(args)
    elif args.command == 'compare':
        compare(args)
    elif args.command == 'demo':
        demo(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
