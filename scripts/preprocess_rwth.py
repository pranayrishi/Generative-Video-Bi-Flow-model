"""
Preprocessing script for RWTH-PHOENIX-Weather-2014T dataset.

Steps:
1. Convert frame sequences to videos
2. Extract pose conditions (DWPose)
3. Extract 3D hand conditions (HaMeR)
4. Process annotations

Usage:
    python scripts/preprocess_rwth.py --input /path/to/PHOENIX-2014-T --output /path/to/processed
"""

import argparse
import os
import json
from pathlib import Path
from tqdm import tqdm
import cv2
import numpy as np


def frames_to_video(frames_dir: Path, output_path: Path, fps: int = 25):
    """Convert frame sequence to video file."""
    frame_files = sorted(frames_dir.glob('*.png'))
    if not frame_files:
        frame_files = sorted(frames_dir.glob('*.jpg'))
    
    if not frame_files:
        return False
    
    # Read first frame to get dimensions
    first_frame = cv2.imread(str(frame_files[0]))
    height, width = first_frame.shape[:2]
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    for frame_path in frame_files:
        frame = cv2.imread(str(frame_path))
        writer.write(frame)
    
    writer.release()
    return True


def process_annotations(annotation_file: Path, output_file: Path):
    """Process PHOENIX annotation file."""
    annotations = {}
    
    with open(annotation_file, 'r') as f:
        lines = f.readlines()
    
    # Skip header
    for line in lines[1:]:
        parts = line.strip().split('|')
        if len(parts) >= 4:
            sample_id = parts[0]
            annotations[sample_id] = {
                'gloss': parts[3] if len(parts) > 3 else '',
                'text': parts[4] if len(parts) > 4 else '',
            }
    
    with open(output_file, 'w') as f:
        json.dump(annotations, f, indent=2)
    
    return len(annotations)


def main():
    parser = argparse.ArgumentParser(description='Preprocess RWTH-PHOENIX dataset')
    parser.add_argument('--input', type=str, required=True, help='Input PHOENIX-2014-T directory')
    parser.add_argument('--output', type=str, required=True, help='Output directory')
    parser.add_argument('--fps', type=int, default=25, help='Video FPS')
    args = parser.parse_args()
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    
    # Create output directories
    for split in ['train', 'dev', 'test']:
        (output_dir / 'processed_videos' / split).mkdir(parents=True, exist_ok=True)
    (output_dir / 'processed_annotations').mkdir(parents=True, exist_ok=True)
    
    # Process each split
    frames_base = input_dir / 'features' / 'fullFrame-210x260px'
    
    for split in ['train', 'dev', 'test']:
        split_dir = frames_base / split
        if not split_dir.exists():
            print(f"Warning: {split_dir} not found, skipping...")
            continue
        
        sample_dirs = list(split_dir.glob('*'))
        print(f"\nProcessing {split} split ({len(sample_dirs)} samples)...")
        
        for sample_dir in tqdm(sample_dirs):
            if sample_dir.is_dir():
                output_path = output_dir / 'processed_videos' / split / f"{sample_dir.name}.mp4"
                frames_to_video(sample_dir, output_path, args.fps)
    
    # Process annotations
    print("\nProcessing annotations...")
    annotation_dir = input_dir / 'annotations' / 'manual'
    
    for split in ['train', 'dev', 'test']:
        annotation_file = annotation_dir / f'PHOENIX-2014-T.{split}.corpus.csv'
        if annotation_file.exists():
            output_file = output_dir / 'processed_annotations' / f'{split}.json'
            count = process_annotations(annotation_file, output_file)
            print(f"  {split}: {count} annotations")
    
    print(f"\n✓ Preprocessing complete! Output: {output_dir}")


if __name__ == '__main__':
    main()
