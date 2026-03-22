"""
Preprocessing utilities for sign language video generation.

Includes video preprocessing and pose/hand extraction.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Dict
import cv2
from tqdm import tqdm


class VideoPreprocessor:
    """
    Preprocess videos for training.
    
    Operations:
    - Resize to target resolution
    - Extract frames
    - Normalize
    - Augmentation (optional)
    """
    
    def __init__(
        self,
        frame_size: int = 256,
        fps: int = 25,
        normalize: bool = True,
        mean: Tuple[float, ...] = (0.5, 0.5, 0.5),
        std: Tuple[float, ...] = (0.5, 0.5, 0.5),
    ):
        self.frame_size = frame_size
        self.fps = fps
        self.normalize = normalize
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
    
    def load_video(self, video_path: str) -> np.ndarray:
        """
        Load video from file.
        
        Args:
            video_path: Path to video file
        
        Returns:
            [T, H, W, C] numpy array (uint8)
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        
        cap.release()
        
        if len(frames) == 0:
            raise ValueError(f"Could not load video: {video_path}")
        
        return np.stack(frames)
    
    def resize(self, video: np.ndarray) -> np.ndarray:
        """Resize video frames to target size."""
        resized = []
        for frame in video:
            frame = cv2.resize(frame, (self.frame_size, self.frame_size))
            resized.append(frame)
        return np.stack(resized)
    
    def normalize_video(self, video: np.ndarray) -> np.ndarray:
        """Normalize video to [-1, 1] or [0, 1]."""
        video = video.astype(np.float32) / 255.0
        
        if self.normalize:
            video = (video - self.mean) / self.std
        
        return video
    
    def denormalize_video(self, video: np.ndarray) -> np.ndarray:
        """Denormalize video back to [0, 255]."""
        if self.normalize:
            video = video * self.std + self.mean
        
        video = (video * 255).clip(0, 255).astype(np.uint8)
        return video
    
    def __call__(self, video_path: str) -> np.ndarray:
        """Process video file."""
        video = self.load_video(video_path)
        video = self.resize(video)
        video = self.normalize_video(video)
        return video
    
    def process_directory(
        self,
        input_dir: str,
        output_dir: str,
        extension: str = '.mp4',
    ):
        """Process all videos in a directory."""
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        video_files = list(input_dir.glob(f'*{extension}'))
        
        for video_path in tqdm(video_files, desc='Processing videos'):
            try:
                video = self(str(video_path))
                output_path = output_dir / f"{video_path.stem}.npy"
                np.save(output_path, video)
            except Exception as e:
                print(f"Error processing {video_path}: {e}")


class PoseExtractor:
    """
    Extract pose keypoints from videos.
    
    Uses DWPose or MediaPipe for 2D pose estimation.
    """
    
    def __init__(
        self,
        model_type: str = 'mediapipe',
        device: str = 'cuda',
    ):
        self.model_type = model_type
        self.device = device
        self._load_model()
    
    def _load_model(self):
        """Load pose estimation model."""
        if self.model_type == 'mediapipe':
            try:
                import mediapipe as mp
                self.mp_pose = mp.solutions.pose
                self.pose_model = self.mp_pose.Pose(
                    static_image_mode=False,
                    model_complexity=2,
                    enable_segmentation=False,
                    min_detection_confidence=0.5,
                )
                self.mp_hands = mp.solutions.hands
                self.hands_model = self.mp_hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    min_detection_confidence=0.5,
                )
            except ImportError:
                print("Warning: MediaPipe not installed.")
                self.pose_model = None
    
    def extract_pose(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract 2D pose from frame.
        
        Args:
            frame: [H, W, C] RGB image
        
        Returns:
            [K, 2] keypoints (K=34 for DWPose-like format)
        """
        if self.pose_model is None:
            return np.zeros((34, 2), dtype=np.float32)
        
        results = self.pose_model.process(frame)
        
        if results.pose_landmarks is None:
            return np.zeros((34, 2), dtype=np.float32)
        
        # Extract landmarks
        landmarks = results.pose_landmarks.landmark
        keypoints = []
        
        for lm in landmarks[:33]:  # MediaPipe has 33 landmarks
            keypoints.append([lm.x, lm.y])
        
        # Pad to 34 keypoints if needed
        while len(keypoints) < 34:
            keypoints.append([0.0, 0.0])
        
        return np.array(keypoints[:34], dtype=np.float32)
    
    def extract_hands(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract 3D hand keypoints from frame.
        
        Args:
            frame: [H, W, C] RGB image
        
        Returns:
            [2, 21, 3] hand keypoints (left, right)
        """
        if not hasattr(self, 'hands_model') or self.hands_model is None:
            return np.zeros((2, 21, 3), dtype=np.float32)
        
        results = self.hands_model.process(frame)
        
        hands = np.zeros((2, 21, 3), dtype=np.float32)
        
        if results.multi_hand_landmarks is None:
            return hands
        
        for i, (hand_landmarks, handedness) in enumerate(
            zip(results.multi_hand_landmarks, results.multi_handedness)
        ):
            # Determine left/right
            label = handedness.classification[0].label
            hand_idx = 0 if label == 'Left' else 1
            
            # Extract landmarks
            for j, lm in enumerate(hand_landmarks.landmark):
                hands[hand_idx, j] = [lm.x, lm.y, lm.z]
        
        return hands
    
    def process_video(self, video: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract pose and hands from video.
        
        Args:
            video: [T, H, W, C] video frames
        
        Returns:
            Tuple of (pose, hands) arrays
        """
        poses = []
        hands = []
        
        for frame in video:
            pose = self.extract_pose(frame)
            hand = self.extract_hands(frame)
            poses.append(pose)
            hands.append(hand)
        
        return np.stack(poses), np.stack(hands)
    
    def process_directory(
        self,
        video_dir: str,
        pose_output_dir: str,
        hand_output_dir: str,
    ):
        """Process all videos in directory."""
        video_dir = Path(video_dir)
        pose_output_dir = Path(pose_output_dir)
        hand_output_dir = Path(hand_output_dir)
        
        pose_output_dir.mkdir(parents=True, exist_ok=True)
        hand_output_dir.mkdir(parents=True, exist_ok=True)
        
        video_files = list(video_dir.glob('*.npy')) + list(video_dir.glob('*.mp4'))
        
        for video_path in tqdm(video_files, desc='Extracting poses'):
            try:
                # Load video
                if video_path.suffix == '.npy':
                    video = np.load(video_path)
                else:
                    preprocessor = VideoPreprocessor()
                    video = preprocessor.load_video(str(video_path))
                
                # Extract
                poses, hands = self.process_video(video)
                
                # Save
                np.save(pose_output_dir / f"{video_path.stem}.npy", poses)
                np.save(hand_output_dir / f"{video_path.stem}.npy", hands)
                
            except Exception as e:
                print(f"Error processing {video_path}: {e}")


class VideoAugmentor:
    """
    Data augmentation for sign language videos.
    
    Note: Be careful with horizontal flip for signed languages
    as it can change meaning.
    """
    
    def __init__(
        self,
        random_flip: bool = False,  # Careful: can change sign meaning
        color_jitter: bool = True,
        random_crop: bool = True,
        crop_scale: Tuple[float, float] = (0.9, 1.0),
    ):
        self.random_flip = random_flip
        self.color_jitter = color_jitter
        self.random_crop = random_crop
        self.crop_scale = crop_scale
    
    def __call__(self, video: np.ndarray) -> np.ndarray:
        """
        Apply augmentation to video.
        
        Args:
            video: [T, H, W, C] video (float32, normalized)
        
        Returns:
            Augmented video
        """
        # Random horizontal flip
        if self.random_flip and np.random.rand() > 0.5:
            video = video[:, :, ::-1]
        
        # Color jitter
        if self.color_jitter:
            # Brightness
            video = video * np.random.uniform(0.9, 1.1)
            # Contrast
            mean = video.mean()
            video = (video - mean) * np.random.uniform(0.9, 1.1) + mean
            # Clip
            video = np.clip(video, 0, 1)
        
        # Random crop
        if self.random_crop:
            T, H, W, C = video.shape
            scale = np.random.uniform(*self.crop_scale)
            new_h, new_w = int(H * scale), int(W * scale)
            
            top = np.random.randint(0, H - new_h + 1)
            left = np.random.randint(0, W - new_w + 1)
            
            video = video[:, top:top+new_h, left:left+new_w]
            
            # Resize back
            resized = []
            for frame in video:
                frame = cv2.resize(frame, (W, H))
                resized.append(frame)
            video = np.stack(resized)
        
        return video


__all__ = [
    'VideoPreprocessor',
    'PoseExtractor',
    'VideoAugmentor',
]
