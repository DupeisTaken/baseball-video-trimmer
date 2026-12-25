"""Backwards-compatible entry point for video throw recognition.

The recognition stack is organized cleanly under `throwtrim.recognition`:
  - `frames.py`: FFmpeg CUDA/CPU frame extraction and smoothing helpers
  - `audio.py`: Multi-band glove-pop, plyo wall-thud, and hand-clap analysis
  - `pose.py`: MediaPipe Pose tracking, scale-aware association, track stitching & gap interpolation
  - `gestures.py`: Post-throw highlight marker gesture scoring
  - `features.py`: 40-dimensional mirror-invariant kinematic/motion/audio feature extraction
  - `model.py`: Pure-NumPy multi-scale residual dilated 1D TCN (release + drill-activity heads)
  - `pipeline.py`: End-to-end orchestration producing cached `TimelineSignals`
"""

from __future__ import annotations

from .recognition.gestures import GESTURE_KEYS
from .recognition.pipeline import analyze_video, extract_video_data

__all__ = ["GESTURE_KEYS", "analyze_video", "extract_video_data"]
