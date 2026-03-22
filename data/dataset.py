"""
Dataset classes for sign language video generation.

Supports RWTH-PHOENIX-Weather-2014T and How2Sign datasets.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import json
from typing import Optional, Dict, List, Tuple, Any
import cv2


class SignLanguageDataset(Dataset):
    """
    Base dataset class for sign language videos.
    
    Loads videos with corresponding pose and hand conditions.
    """
    
    def __init__(
        self,
        data_root: str,
        annotation_file: str,
        video_dir: str = "processed_videos",
        pose_dir: str = "poses",
        hand_dir: str = "hands3d",
        frame_size: int = 256,
        num_frames: int = 24,
        transform: Optional[Any] = None,
        load_text: bool = True,
    ):
        self.data_root = Path(data_root)
        self.video_dir = self.data_root / video_dir
        self.pose_dir = self.data_root / pose_dir
        self.hand_dir = self.data_root / hand_dir
        self.frame_size = frame_size
        self.num_frames = num_frames
        self.transform = transform
        self.load_text = load_text
        
        # Load annotations
        annotation_path = self.data_root / annotation_file
        with open(annotation_path, 'r') as f:
            self.annotations = json.load(f)
        
        self.samples = list(self.annotations.keys())
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def _load_video(self, video_path: Path) -> np.ndarray:
        """Load video frames from file."""
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.frame_size, self.frame_size))
            frames.append(frame)
        
        cap.release()
        
        if len(frames) == 0:
            raise ValueError(f"Could not load video: {video_path}")
        
        return np.stack(frames)
    
    def _sample_frames(self, video: np.ndarray) -> np.ndarray:
        """Sample fixed number of frames from video."""
        total_frames = len(video)
        
        if total_frames >= self.num_frames:
            # Uniform sampling
            indices = np.linspace(0, total_frames - 1, self.num_frames).astype(int)
        else:
            # Repeat last frame if video is too short
            indices = list(range(total_frames))
            indices.extend([total_frames - 1] * (self.num_frames - total_frames))
        
        return video[indices]
    
    def _load_pose(self, sample_id: str) -> np.ndarray:
        """Load pose keypoints."""
        pose_path = self.pose_dir / f"{sample_id}.npy"
        if pose_path.exists():
            pose = np.load(pose_path)
            # Ensure correct shape [T, K, 2]
            if pose.ndim == 2:
                pose = pose.reshape(-1, 34, 2)
            return pose
        return np.zeros((self.num_frames, 34, 2), dtype=np.float32)
    
    def _load_hands(self, sample_id: str) -> np.ndarray:
        """Load 3D hand keypoints."""
        hand_path = self.hand_dir / f"{sample_id}.npy"
        if hand_path.exists():
            hands = np.load(hand_path)
            # Ensure correct shape [T, 2, 21, 3]
            if hands.ndim == 3:
                hands = hands.reshape(-1, 2, 21, 3)
            return hands
        return np.zeros((self.num_frames, 2, 21, 3), dtype=np.float32)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample_id = self.samples[idx]
        annotation = self.annotations[sample_id]
        
        # Load video
        video_path = self.video_dir / f"{sample_id}.mp4"
        if not video_path.exists():
            video_path = self.video_dir / f"{sample_id}.avi"
        
        video = self._load_video(video_path)
        video = self._sample_frames(video)
        
        # Load conditions
        pose = self._load_pose(sample_id)
        pose = self._sample_frames(pose) if len(pose) > 1 else np.tile(pose, (self.num_frames, 1, 1))
        
        hands = self._load_hands(sample_id)
        hands = self._sample_frames(hands) if len(hands) > 1 else np.tile(hands, (self.num_frames, 1, 1, 1))
        
        # Normalize video to [0, 1]
        video = video.astype(np.float32) / 255.0
        
        # Apply transform if provided
        if self.transform is not None:
            video = self.transform(video)
        
        result = {
            'sample_id': sample_id,
            'video': torch.from_numpy(video).permute(3, 0, 1, 2),  # [C, T, H, W]
            'pose': torch.from_numpy(pose.astype(np.float32)),  # [T, K, 2]
            'hands': torch.from_numpy(hands.astype(np.float32)),  # [T, 2, 21, 3]
        }
        
        # Add text if available
        if self.load_text:
            result['gloss'] = annotation.get('gloss', '')
            result['text'] = annotation.get('text', annotation.get('translation', ''))
        
        return result


class RWTHDataset(SignLanguageDataset):
    """
    RWTH-PHOENIX-Weather-2014T Dataset.
    
    German Sign Language weather broadcasts.
    """
    
    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        **kwargs,
    ):
        annotation_file = f"processed_annotations/{split}.json"
        super().__init__(data_root, annotation_file, **kwargs)
        self.split = split


class How2SignDataset(SignLanguageDataset):
    """
    How2Sign Dataset.
    
    American Sign Language instructional videos.
    """
    
    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        **kwargs,
    ):
        annotation_file = f"processed_annotations/{split}.json"
        super().__init__(data_root, annotation_file, **kwargs)
        self.split = split


class SignLanguageDataModule:
    """
    Data module for training and evaluation.
    
    Provides train, validation, and test dataloaders.
    """
    
    def __init__(
        self,
        data_root: str,
        dataset_type: str = 'RWTH',
        frame_size: int = 256,
        num_frames: int = 24,
        batch_size: int = 4,
        num_workers: int = 4,
    ):
        self.data_root = data_root
        self.frame_size = frame_size
        self.num_frames = num_frames
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        DatasetClass = RWTHDataset if dataset_type == 'RWTH' else How2SignDataset
        
        self.train_dataset = DatasetClass(
            data_root=data_root,
            split='train',
            frame_size=frame_size,
            num_frames=num_frames,
        )
        
        self.val_dataset = DatasetClass(
            data_root=data_root,
            split='dev' if dataset_type == 'RWTH' else 'val',
            frame_size=frame_size,
            num_frames=num_frames,
        )
        
        self.test_dataset = DatasetClass(
            data_root=data_root,
            split='test',
            frame_size=frame_size,
            num_frames=num_frames,
        )
    
    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )
    
    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
    
    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )


def create_dummy_dataset(
    output_dir: str,
    num_samples: int = 10,
    num_frames: int = 24,
    frame_size: int = 256,
):
    """
    Create dummy dataset for testing.
    
    Useful for verifying the pipeline before real data is available.
    """
    output_dir = Path(output_dir)
    (output_dir / 'processed_videos' / 'train').mkdir(parents=True, exist_ok=True)
    (output_dir / 'poses' / 'train').mkdir(parents=True, exist_ok=True)
    (output_dir / 'hands3d' / 'train').mkdir(parents=True, exist_ok=True)
    (output_dir / 'processed_annotations').mkdir(parents=True, exist_ok=True)
    
    annotations = {}
    
    for i in range(num_samples):
        sample_id = f"sample_{i:04d}"
        
        # Create dummy video
        video = np.random.randint(0, 255, (num_frames, frame_size, frame_size, 3), dtype=np.uint8)
        video_path = output_dir / 'processed_videos' / 'train' / f"{sample_id}.npy"
        np.save(video_path, video)
        
        # Create dummy pose
        pose = np.random.randn(num_frames, 34, 2).astype(np.float32)
        pose_path = output_dir / 'poses' / 'train' / f"{sample_id}.npy"
        np.save(pose_path, pose)
        
        # Create dummy hands
        hands = np.random.randn(num_frames, 2, 21, 3).astype(np.float32)
        hands_path = output_dir / 'hands3d' / 'train' / f"{sample_id}.npy"
        np.save(hands_path, hands)
        
        # Add annotation
        annotations[sample_id] = {
            'gloss': f'GLOSS_{i}',
            'text': f'Sample text {i}',
        }
    
    # Save annotations
    with open(output_dir / 'processed_annotations' / 'train.json', 'w') as f:
        json.dump(annotations, f, indent=2)
    
    print(f"Created dummy dataset with {num_samples} samples at {output_dir}")


__all__ = [
    'SignLanguageDataset',
    'RWTHDataset',
    'How2SignDataset',
    'SignLanguageDataModule',
    'create_dummy_dataset',
]
