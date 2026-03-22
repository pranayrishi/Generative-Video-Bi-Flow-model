"""
Data modules for sign language video generation.

Provides dataset classes and preprocessing utilities for:
- RWTH-PHOENIX-Weather-2014T (German Sign Language)
- How2Sign (American Sign Language)
"""

from .dataset import SignLanguageDataset, RWTHDataset, How2SignDataset
from .preprocessing import VideoPreprocessor, PoseExtractor

__all__ = [
    'SignLanguageDataset',
    'RWTHDataset',
    'How2SignDataset',
    'VideoPreprocessor',
    'PoseExtractor',
]
