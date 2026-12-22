"""
Temporal Frame Selector & Sequence Padder for RT-STAMP-SLR.
Creates fixed-length temporal sequences (default T=30) with explicit padding masks.
"""

from typing import List, Tuple
import numpy as np
from src.landmark_extractor import FEATURE_DIM

DEFAULT_SEQ_LEN = 30


def select_or_pad_sequence(
    frames: List[np.ndarray],
    target_len: int = DEFAULT_SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a variable-length list of 266-D frame vectors into (seq [T, D], mask [T]).
    - If len(frames) > target_len: uniform chronological sampling.
    - If len(frames) < target_len: zero-padding at the end with mask = 0.0.
    """
    if not frames:
        return (
            np.zeros((target_len, FEATURE_DIM), dtype=np.float32),
            np.zeros(target_len, dtype=np.float32),
        )

    arr = np.asarray(frames, dtype=np.float32)
    n = arr.shape[0]

    if n == target_len:
        return arr, np.ones(target_len, dtype=np.float32)

    if n > target_len:
        indices = np.linspace(0, n - 1, target_len, dtype=int)
        return arr[indices], np.ones(target_len, dtype=np.float32)

    seq = np.zeros((target_len, FEATURE_DIM), dtype=np.float32)
    mask = np.zeros(target_len, dtype=np.float32)
    seq[:n] = arr
    mask[:n] = 1.0
    return seq, mask
