"""
Identity Similarity Score (IDS) Calculator.

Measures how well generated videos preserve signer identity
by comparing face embeddings between reference and generated frames.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Union, List
import cv2


class IdentityScorer:
    """
    Calculate Identity Similarity Score (IDS).
    
    Uses face recognition models to compare identity
    between reference and generated videos.
    """
    
    def __init__(
        self,
        device: str = 'cuda',
        model_name: str = 'arcface',
    ):
        self.device = device
        self.model_name = model_name
        self.face_detector = None
        self.face_encoder = None
        self._load_models()
    
    def _load_models(self):
        """Load face detection and recognition models."""
        try:
            # Try InsightFace
            from insightface.app import FaceAnalysis
            self.face_app = FaceAnalysis(
                name='buffalo_l',
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            self.face_app.prepare(ctx_id=0, det_size=(640, 640))
            self.use_insightface = True
        except ImportError:
            print("Warning: InsightFace not available. Using fallback.")
            self.use_insightface = False
            self._load_fallback_models()
    
    def _load_fallback_models(self):
        """Load fallback face detection using OpenCV."""
        # Load Haar cascade for face detection
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
    
    def detect_face(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect and extract face from frame.
        
        Args:
            frame: [H, W, C] uint8 BGR image
        
        Returns:
            Face crop or None if no face detected
        """
        if self.use_insightface:
            faces = self.face_app.get(frame)
            if len(faces) > 0:
                # Return embedding of largest face
                return faces[0].embedding
            return None
        else:
            # Fallback: simple face crop
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) > 0:
                # Get largest face
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                face = frame[y:y+h, x:x+w]
                face = cv2.resize(face, (112, 112))
                return face.flatten().astype(np.float32)
            return None
    
    def get_embedding(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Get face embedding from frame.
        
        Args:
            frame: [H, W, C] uint8 BGR image
        
        Returns:
            Face embedding or None
        """
        if self.use_insightface:
            faces = self.face_app.get(frame)
            if len(faces) > 0:
                return faces[0].embedding
            return None
        else:
            face = self.detect_face(frame)
            if face is not None:
                # Normalize as simple embedding
                return face / (np.linalg.norm(face) + 1e-8)
            return None
    
    def compute_similarity(
        self,
        emb1: np.ndarray,
        emb2: np.ndarray,
    ) -> float:
        """
        Compute cosine similarity between embeddings.
        
        Args:
            emb1: First embedding
            emb2: Second embedding
        
        Returns:
            Cosine similarity in [0, 1]
        """
        emb1 = emb1 / (np.linalg.norm(emb1) + 1e-8)
        emb2 = emb2 / (np.linalg.norm(emb2) + 1e-8)
        
        similarity = np.dot(emb1, emb2)
        
        # Convert from [-1, 1] to [0, 1]
        return (similarity + 1) / 2
    
    def compute_video_ids(
        self,
        reference_frame: np.ndarray,
        generated_video: np.ndarray,
    ) -> dict:
        """
        Compute IDS for generated video against reference.
        
        Args:
            reference_frame: [H, W, C] reference frame (first frame)
            generated_video: [T, H, W, C] generated video
        
        Returns:
            Dictionary with ids_mean, ids_std
        """
        # Get reference embedding
        ref_emb = self.get_embedding(reference_frame)
        if ref_emb is None:
            return {'ids_mean': 0.0, 'ids_std': 0.0}
        
        # Get embeddings for each generated frame
        similarities = []
        for t in range(generated_video.shape[0]):
            gen_emb = self.get_embedding(generated_video[t])
            if gen_emb is not None:
                sim = self.compute_similarity(ref_emb, gen_emb)
                similarities.append(sim)
        
        if len(similarities) == 0:
            return {'ids_mean': 0.0, 'ids_std': 0.0}
        
        return {
            'ids_mean': float(np.mean(similarities)),
            'ids_std': float(np.std(similarities)),
        }
    
    def __call__(
        self,
        reference_frames: Union[np.ndarray, List[np.ndarray]],
        generated_videos: np.ndarray,
    ) -> dict:
        """
        Compute IDS for batch of videos.
        
        Args:
            reference_frames: [N, H, W, C] or list of reference frames
            generated_videos: [N, T, H, W, C] generated videos
        
        Returns:
            Dictionary with aggregated IDS metrics
        """
        if isinstance(reference_frames, list):
            reference_frames = np.stack(reference_frames)
        
        all_ids = []
        N = generated_videos.shape[0]
        
        for n in range(N):
            result = self.compute_video_ids(
                reference_frames[n],
                generated_videos[n],
            )
            all_ids.append(result['ids_mean'])
        
        return {
            'ids_mean': float(np.mean(all_ids)),
            'ids_std': float(np.std(all_ids)),
        }


__all__ = ['IdentityScorer']
