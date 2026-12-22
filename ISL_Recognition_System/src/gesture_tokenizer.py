"""
Gesture Tokenizer / Feature Normalizer for RT-STAMP-SLR.
Fits normalization statistics strictly on training data (ignoring padded frames)
and persists preprocessing_config.json for consistent inference.
"""

import json
import os
from typing import Optional
import numpy as np


class FeatureNormalizer:
    """Z-score normalizer fit strictly on valid (non-padded) training frames."""

    def __init__(self, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None):
        self.mean = mean
        self.std = std

    def fit(self, X_train: np.ndarray, masks_train: np.ndarray) -> "FeatureNormalizer":
        """
        X_train: [N, T, D]
        masks_train: [N, T] (1.0 for real frames, 0.0 for padded)
        """
        valid = masks_train > 0.5
        valid_frames = X_train[valid]
        if valid_frames.shape[0] == 0:
            self.mean = np.zeros(X_train.shape[-1], dtype=np.float32)
            self.std = np.ones(X_train.shape[-1], dtype=np.float32)
            return self

        self.mean = np.mean(valid_frames, axis=0).astype(np.float32)
        self.std = np.std(valid_frames, axis=0).astype(np.float32)
        self.std = np.where(self.std < 1e-4, 1.0, self.std).astype(np.float32)
        return self

    def transform(self, X: np.ndarray, masks: Optional[np.ndarray] = None) -> np.ndarray:
        """Normalize [..., D] features and keep padded frames at 0.0."""
        if self.mean is None or self.std is None:
            return X.astype(np.float32)
        out = ((X - self.mean) / self.std).astype(np.float32)
        if masks is not None:
            out = out * masks[..., None]
        return out

    def save(self, path: str, seq_len: int, feature_dim: int):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "seq_len": int(seq_len),
            "feature_dim": int(feature_dim),
            "mean": self.mean.tolist() if self.mean is not None else [],
            "std": self.std.tolist() if self.std is not None else [],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "FeatureNormalizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        mean = np.asarray(payload["mean"], dtype=np.float32)
        std = np.asarray(payload["std"], dtype=np.float32)
        return cls(mean=mean, std=std)
