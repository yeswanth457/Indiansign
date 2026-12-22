"""
Landmark Feature Extractor for RT-STAMP-SLR.
Extracts full 21x3 hand geometry per hand (Left/Right preserved),
two-hand relative geometry, explicit validity masks, temporal motion,
and the 6D coarse token [Hx, Hy, Mx, My, Rx, Ry] as an additional feature.
"""

import math
from typing import Dict, List, Optional, Tuple
import numpy as np

NUM_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
HAND_DIM = NUM_LANDMARKS * COORDS_PER_LANDMARK  # 63
TWO_HAND_REL_DIM = 4  # dx, dy, dz, distance
TOKEN_6D_DIM = 6      # [Hx, Hy, Mx, My, Rx, Ry]
MOTION_DIM = HAND_DIM * 2  # 126
VALIDITY_DIM = 4      # [left_valid, right_valid, both_valid, pose_valid]

FEATURE_DIM = (HAND_DIM * 2) + TWO_HAND_REL_DIM + TOKEN_6D_DIM + MOTION_DIM + VALIDITY_DIM  # 266


def normalize_hand_landmarks(landmarks: List) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """
    Normalize 21x3 landmarks relative to wrist (index 0) and hand scale
    (wrist to middle MCP index 9). Accepts either list of dicts [{'x','y','z'}]
    from HandDetector or list/array of [x, y, z]. Returns (flat_63, wrist_xyz).
    """
    if landmarks and isinstance(landmarks[0], dict):
        arr = np.asarray(
            [[lm.get("x", 0.0), lm.get("y", 0.0), lm.get("z", 0.0)] for lm in landmarks],
            dtype=np.float32,
        )
    else:
        arr = np.asarray(landmarks, dtype=np.float32)

    if arr.shape != (NUM_LANDMARKS, COORDS_PER_LANDMARK):
        return np.zeros(HAND_DIM, dtype=np.float32), (0.0, 0.0, 0.0)

    wrist = arr[0].copy()
    rel = arr - wrist

    # Scale by palm size (wrist to middle_mcp) to be invariant to camera distance
    scale = float(np.linalg.norm(rel[9, :2]))
    if scale < 1e-4:
        scale = float(np.max(np.linalg.norm(rel[:, :2], axis=1)))
    if scale < 1e-4:
        scale = 1.0

    rel = rel / scale
    return rel.reshape(-1).astype(np.float32), (float(wrist[0]), float(wrist[1]), float(wrist[2]))


class LandmarkFeatureExtractor:
    """
    Converts per-frame MediaPipe hand detection output into a fixed 266-D feature vector
    with explicit missing-hand masks and frame-to-frame motion.
    """

    def __init__(self):
        self.prev_left_norm: Optional[np.ndarray] = None
        self.prev_right_norm: Optional[np.ndarray] = None
        self.prev_center: Optional[Tuple[float, float]] = None

    def reset(self):
        """Reset temporal state at gesture/clip boundaries."""
        self.prev_left_norm = None
        self.prev_right_norm = None
        self.prev_center = None

    def extract_frame_features(
        self,
        hands_data: List[Dict],
        shoulder_center: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Build the 266-D feature vector for a single frame.
        Absent hands remain zeros with validity_mask = 0.0 (never fabricated).
        """
        left_hand = next((h for h in hands_data if h.get("label") == "Left"), None)
        right_hand = next((h for h in hands_data if h.get("label") == "Right"), None)

        left_norm = np.zeros(HAND_DIM, dtype=np.float32)
        right_norm = np.zeros(HAND_DIM, dtype=np.float32)
        left_valid = 0.0
        right_valid = 0.0
        left_wrist = (0.0, 0.0, 0.0)
        right_wrist = (0.0, 0.0, 0.0)

        if left_hand and left_hand.get("landmarks"):
            left_norm, left_wrist = normalize_hand_landmarks(left_hand["landmarks"])
            left_valid = 1.0

        if right_hand and right_hand.get("landmarks"):
            right_norm, right_wrist = normalize_hand_landmarks(right_hand["landmarks"])
            right_valid = 1.0

        both_valid = 1.0 if (left_valid > 0.5 and right_valid > 0.5) else 0.0
        pose_valid = 1.0 if shoulder_center is not None else 0.0
        sx, sy = shoulder_center if shoulder_center is not None else (0.5, 0.5)

        # Two-hand relative geometry
        if both_valid > 0.5:
            dx = right_wrist[0] - left_wrist[0]
            dy = right_wrist[1] - left_wrist[1]
            dz = right_wrist[2] - left_wrist[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            two_hand_rel = np.array([dx, dy, dz, dist], dtype=np.float32)
        else:
            two_hand_rel = np.zeros(TWO_HAND_REL_DIM, dtype=np.float32)

        # 6D coarse token [Hx, Hy, Mx, My, Rx, Ry]
        if both_valid > 0.5:
            hx = 0.5 * (left_wrist[0] + right_wrist[0])
            hy = 0.5 * (left_wrist[1] + right_wrist[1])
        elif right_valid > 0.5:
            hx, hy = right_wrist[0], right_wrist[1]
        elif left_valid > 0.5:
            hx, hy = left_wrist[0], left_wrist[1]
        else:
            hx, hy = 0.0, 0.0

        if (left_valid > 0.5 or right_valid > 0.5) and self.prev_center is not None:
            mx = hx - self.prev_center[0]
            my = hy - self.prev_center[1]
        else:
            mx, my = 0.0, 0.0

        if left_valid > 0.5 or right_valid > 0.5:
            rx = hx - sx
            ry = hy - sy
            self.prev_center = (hx, hy)
        else:
            rx, ry = 0.0, 0.0
            self.prev_center = None

        token_6d = np.array([hx, hy, mx, my, rx, ry], dtype=np.float32)

        # Temporal frame-to-frame motion of normalized hand shape
        if left_valid > 0.5 and self.prev_left_norm is not None:
            left_motion = left_norm - self.prev_left_norm
        else:
            left_motion = np.zeros(HAND_DIM, dtype=np.float32)

        if right_valid > 0.5 and self.prev_right_norm is not None:
            right_motion = right_norm - self.prev_right_norm
        else:
            right_motion = np.zeros(HAND_DIM, dtype=np.float32)

        self.prev_left_norm = left_norm.copy() if left_valid > 0.5 else None
        self.prev_right_norm = right_norm.copy() if right_valid > 0.5 else None

        validity = np.array([left_valid, right_valid, both_valid, pose_valid], dtype=np.float32)

        feat = np.concatenate([
            left_norm,
            right_norm,
            two_hand_rel,
            token_6d,
            left_motion,
            right_motion,
            validity,
        ]).astype(np.float32)

        meta = {
            "left_valid": left_valid,
            "right_valid": right_valid,
            "both_valid": both_valid,
            "pose_valid": pose_valid,
            "motion_magnitude": float(np.mean(np.abs(left_motion)) + np.mean(np.abs(right_motion))),
        }
        return feat, meta
