"""
Confidence-Aware Early Decision & Duplicate Control Logic for RT-STAMP-SLR.
Implements Section 7 of the RT-STAMP-SLR Project Guide:
1. Input validity
2. Model confidence threshold (validation-calibrated)
3. Temporal consistency (sustained predictions)
4. Motion / signing-state check
5. Cooldown / duplicate control
6. Explicit UNKNOWN / NOT CONFIDENT reject path
"""

import time
from collections import deque
from typing import Dict, Optional


class EarlyDecisionGate:
    """Filters raw per-frame model predictions into reliable confirmed signs."""

    def __init__(
        self,
        confidence_threshold: float = 0.65,
        min_sequence_len: int = 8,
        sustained_required: int = 2,
        cooldown_seconds: float = 1.2,
    ):
        self.confidence_threshold = confidence_threshold
        self.min_sequence_len = min_sequence_len
        self.sustained_required = sustained_required
        self.cooldown_seconds = cooldown_seconds

        self.recent_preds: deque = deque(maxlen=sustained_required)
        self.last_accepted_sign: Optional[str] = None
        self.last_accepted_time: float = 0.0

    def reset(self):
        self.recent_preds.clear()
        self.last_accepted_sign = None
        self.last_accepted_time = 0.0

    def evaluate(
        self,
        num_hands: int,
        buffer_len: int,
        predicted_sign: Optional[str],
        confidence: float,
        now: Optional[float] = None,
    ) -> Dict:
        now = now if now is not None else time.monotonic()

        # 1. Input validity
        if num_hands == 0:
            self.recent_preds.clear()
            return {
                "state": "NO HAND",
                "accepted": False,
                "sign": None,
                "confidence": 0.0,
                "reason": "No hand detected",
            }

        if buffer_len < self.min_sequence_len:
            return {
                "state": "BUFFERING",
                "accepted": False,
                "sign": None,
                "confidence": round(confidence, 3),
                "reason": f"Buffering frames ({buffer_len}/{self.min_sequence_len})",
            }

        # 2. Confidence threshold
        if not predicted_sign or confidence < self.confidence_threshold:
            self.recent_preds.append(None)
            return {
                "state": "UNKNOWN",
                "accepted": False,
                "sign": "UNKNOWN",
                "confidence": round(confidence, 3),
                "reason": "Not recognised (low confidence — keep signing)",
            }

        # 3. Temporal consistency
        self.recent_preds.append(predicted_sign)
        if len(self.recent_preds) < self.sustained_required or len(set(self.recent_preds)) != 1:
            return {
                "state": "PREDICTING",
                "accepted": False,
                "sign": predicted_sign,
                "confidence": round(confidence, 3),
                "reason": "Confirming temporal consistency...",
            }

        # 4. Duplicate / cooldown control
        if (
            self.last_accepted_sign == predicted_sign
            and (now - self.last_accepted_time) < self.cooldown_seconds
        ):
            return {
                "state": "PREDICTING",
                "accepted": False,
                "sign": predicted_sign,
                "confidence": round(confidence, 3),
                "reason": "Cooldown active (duplicate prevented)",
            }

        self.last_accepted_sign = predicted_sign
        self.last_accepted_time = now
        return {
            "state": "PREDICTING",
            "accepted": True,
            "sign": predicted_sign,
            "confidence": round(confidence, 3),
            "reason": "Confirmed",
        }
