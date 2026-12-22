"""
Real-Time Ensemble Inference Engine for RT-STAMP-SLR.
Combines SPOTER Transformer + MLP Baseline + CNN-GRU using validation-optimized
weights and rolling probability smoothing for steady, high-accuracy live prediction.
"""

import json
import os
import time
from collections import deque
from typing import Dict, List, Optional
import numpy as np
import torch

from src.landmark_extractor import LandmarkFeatureExtractor
from src.frame_selector import select_or_pad_sequence, DEFAULT_SEQ_LEN
from src.gesture_tokenizer import FeatureNormalizer
from src.cnn_gru_model import CNNGRUClassifier
from src.mlp_baseline import MLPBaseline
from src.spoter_transformer import SPOTERClassifier
from src.early_decision import EarlyDecisionGate

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")


class CNNGRUInferenceEngine:
    """Manages temporal buffering, normalization, 3-model ensemble inference, and smoothing."""

    def __init__(self):
        self.extractor = LandmarkFeatureExtractor()
        self.seq_len = DEFAULT_SEQ_LEN
        self.buffer: deque = deque(maxlen=self.seq_len)
        self.prob_history: deque = deque(maxlen=5)

        self.model: Optional[CNNGRUClassifier] = None
        self.mlp_model: Optional[MLPBaseline] = None
        self.spoter_model: Optional[SPOTERClassifier] = None
        self.normalizer: Optional[FeatureNormalizer] = None
        self.id_to_label: Dict[str, str] = {}

        self.weights = {"spoter": 0.45, "mlp": 0.35, "cnn_gru": 0.20}
        self.ensemble_active: bool = False
        self.confidence_threshold: float = 0.65
        self.model_loaded: bool = False
        self.is_synthetic_model: bool = True
        self.load_error: Optional[str] = None

        self.gate = EarlyDecisionGate(confidence_threshold=self.confidence_threshold)
        self.last_frame_time: Optional[float] = None
        self.smoothed_fps: float = 0.0

        self._try_load_artifacts()

    def _try_load_artifacts(self):
        ckpt_path = os.path.join(MODELS_DIR, "checkpoints", "cnn_gru_best.pt")
        mlp_path = os.path.join(MODELS_DIR, "checkpoints", "mlp_baseline.pt")
        spoter_path = os.path.join(MODELS_DIR, "checkpoints", "spoter_best.pt")
        norm_path = os.path.join(MODELS_DIR, "preprocessing_config.json")
        lmap_path = os.path.join(MODELS_DIR, "label_map.json")
        ens_path = os.path.join(MODELS_DIR, "ensemble_config.json")

        if not (os.path.exists(ckpt_path) and os.path.exists(norm_path) and os.path.exists(lmap_path)):
            self.model_loaded = False
            return

        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            with open(lmap_path, "r", encoding="utf-8") as f:
                lmap = json.load(f)
            self.id_to_label = lmap["id_to_label"]
            self.normalizer = FeatureNormalizer.load(norm_path)
            self.seq_len = int(ckpt.get("seq_len", DEFAULT_SEQ_LEN))
            self.buffer = deque(maxlen=self.seq_len)

            in_dim = int(ckpt["input_dim"])
            n_cls = int(ckpt["num_classes"])

            self.model = CNNGRUClassifier(input_dim=in_dim, num_classes=n_cls)
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()

            self.mlp_model = None
            if os.path.exists(mlp_path):
                m_ckpt = torch.load(mlp_path, map_location="cpu", weights_only=False)
                if int(m_ckpt["num_classes"]) == n_cls and int(m_ckpt["input_dim"]) == in_dim:
                    self.mlp_model = MLPBaseline(input_dim=in_dim, num_classes=n_cls)
                    self.mlp_model.load_state_dict(m_ckpt["model_state"])
                    self.mlp_model.eval()

            self.spoter_model = None
            if os.path.exists(spoter_path):
                s_ckpt = torch.load(spoter_path, map_location="cpu", weights_only=False)
                if int(s_ckpt["num_classes"]) == n_cls and int(s_ckpt["input_dim"]) == in_dim:
                    self.spoter_model = SPOTERClassifier(input_dim=in_dim, num_classes=n_cls)
                    self.spoter_model.load_state_dict(s_ckpt["model_state"])
                    self.spoter_model.eval()

            self.confidence_threshold = float(ckpt.get("confidence_threshold", 0.65))
            smooth_win = 5
            if os.path.exists(ens_path):
                with open(ens_path, "r", encoding="utf-8") as f:
                    ecfg = json.load(f)
                self.weights = ecfg.get("weights", self.weights)
                self.confidence_threshold = float(ecfg.get("confidence_threshold", self.confidence_threshold))
                smooth_win = int(ecfg.get("smoothing_window", 5))

            self.prob_history = deque(maxlen=max(1, smooth_win))
            self.ensemble_active = (self.mlp_model is not None and self.spoter_model is not None)
            self.gate.confidence_threshold = self.confidence_threshold
            self.is_synthetic_model = bool(ckpt.get("is_synthetic", True))
            self.model_loaded = True
            self.load_error = None
        except Exception as exc:
            self.model_loaded = False
            self.load_error = str(exc)

    def reset_buffer(self):
        self.buffer.clear()
        self.prob_history.clear()
        self.extractor.reset()
        self.gate.reset()

    def process_hands(self, hands_data: List[Dict]) -> Dict:
        now = time.perf_counter()
        if self.last_frame_time is not None:
            dt = max(now - self.last_frame_time, 1e-4)
            inst_fps = 1.0 / dt
            self.smoothed_fps = inst_fps if self.smoothed_fps == 0.0 else (0.8 * self.smoothed_fps + 0.2 * inst_fps)
        self.last_frame_time = now

        active_name = "Ensemble (SPOTER + MLP + CNN-GRU)" if self.ensemble_active else "CNN-GRU"
        num_hands = len(hands_data)
        if num_hands == 0:
            if len(self.buffer) > 0:
                self.buffer.clear()
                self.prob_history.clear()
                self.extractor.reset()
            decision = self.gate.evaluate(0, 0, None, 0.0)
            decision.update({
                "inference_ms": 0.0,
                "fps": round(self.smoothed_fps, 1),
                "buffer_length": 0,
                "model_type": active_name if self.model_loaded else "Rule-based Fallback",
            })
            return decision

        feat, _ = self.extractor.extract_frame_features(hands_data)
        self.buffer.append(feat)

        if not self.model_loaded or self.model is None or self.normalizer is None:
            return {
                "state": "READY",
                "accepted": False,
                "sign": None,
                "confidence": 0.0,
                "reason": "Model checkpoint not loaded",
                "inference_ms": 0.0,
                "fps": round(self.smoothed_fps, 1),
                "buffer_length": len(self.buffer),
                "model_type": "Rule-based Fallback",
            }

        if len(self.buffer) < self.gate.min_sequence_len:
            decision = self.gate.evaluate(num_hands, len(self.buffer), None, 0.0)
            decision.update({
                "inference_ms": 0.0,
                "fps": round(self.smoothed_fps, 1),
                "buffer_length": len(self.buffer),
                "model_type": active_name,
            })
            return decision

        t_inf0 = time.perf_counter()
        seq, mask = select_or_pad_sequence(list(self.buffer), target_len=self.seq_len)
        seq_norm = self.normalizer.transform(seq[None, ...], mask[None, ...])
        tx = torch.from_numpy(seq_norm)
        tm = torch.from_numpy(mask[None, ...])

        with torch.no_grad():
            probs_cnn = torch.softmax(self.model(tx, tm), dim=-1).numpy()[0]
            if self.ensemble_active and self.mlp_model is not None and self.spoter_model is not None:
                probs_mlp = torch.softmax(self.mlp_model(tx, tm), dim=-1).numpy()[0]
                probs_spoter = torch.softmax(self.spoter_model(tx, tm), dim=-1).numpy()[0]
                raw_probs = (
                    self.weights.get("spoter", 0.45) * probs_spoter
                    + self.weights.get("mlp", 0.35) * probs_mlp
                    + self.weights.get("cnn_gru", 0.20) * probs_cnn
                )
            else:
                raw_probs = probs_cnn

        # Temporal probability smoothing across recent frames to suppress single-frame flicker
        self.prob_history.append(raw_probs)
        avg_probs = np.mean(np.stack(list(self.prob_history), axis=0), axis=0)

        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
        best_idx = int(np.argmax(avg_probs))
        best_conf = float(avg_probs[best_idx])
        pred_label = self.id_to_label.get(str(best_idx), "UNKNOWN")

        decision = self.gate.evaluate(num_hands, len(self.buffer), pred_label, best_conf)
        decision.update({
            "inference_ms": round(inf_ms, 2),
            "fps": round(self.smoothed_fps, 1),
            "buffer_length": len(self.buffer),
            "model_type": active_name,
        })
        return decision
