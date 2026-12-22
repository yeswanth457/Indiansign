"""
Custom Sign Store & Live Landmark Template Matcher for RT-STAMP-SLR.
Allows users to define their own ISL signs (name, English meaning, Tamil translation,
category, emoji, description) and capture live MediaPipe hand-landmark samples so
custom signs are recognized immediately before full model retraining.
"""

import json
import os
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.landmark_extractor import normalize_hand_landmarks, HAND_DIM

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_STORE_PATH = os.path.join(PROJECT_ROOT, "data", "custom_signs.json")


def sanitize_sign_key(raw: str) -> str:
    """Convert user-entered label into a clean UPPER_SNAKE_CASE sign key."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", (raw or "").strip()).strip("_").upper()
    return cleaned


def extract_hand_signature(hands_data: List[Dict]) -> Optional[Tuple[np.ndarray, int]]:
    """
    Build a 126-D normalized signature [primary_hand_63, secondary_hand_63]
    with handedness-agnostic primary ordering for reliable single-hand matching.
    Returns (vector_126, num_hands) or None if no hands are present.
    """
    if not hands_data:
        return None

    sorted_hands = sorted(
        hands_data,
        key=lambda h: 0 if h.get("label") == "Right" else 1,
    )
    vec = np.zeros(HAND_DIM * 2, dtype=np.float32)

    primary, _ = normalize_hand_landmarks(sorted_hands[0].get("landmarks", []))
    vec[:HAND_DIM] = primary

    if len(sorted_hands) >= 2:
        secondary, _ = normalize_hand_landmarks(sorted_hands[1].get("landmarks", []))
        vec[HAND_DIM:] = secondary

    norm = float(np.linalg.norm(vec))
    if norm < 1e-4:
        return None
    return vec / norm, min(2, len(sorted_hands))


class CustomSignStore:
    """Persistent JSON store for user-defined signs and live landmark templates."""

    def __init__(self, path: str = DEFAULT_STORE_PATH):
        self.path = path
        self.signs: Dict[str, Dict] = {}
        self.load()

    def load(self):
        if not os.path.exists(self.path):
            self.signs = {}
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                self.signs = raw
            else:
                self.signs = {}
        except Exception:
            self.signs = {}

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.signs, f, ensure_ascii=False, indent=2)

    def upsert_sign(
        self,
        name: str,
        tamil: str = "",
        description: str = "",
        category: str = "Custom",
        emoji: str = "🤟",
        hand_mode: str = "one_hand",
        key: Optional[str] = None,
        enabled: Optional[bool] = None,
    ) -> Dict:
        sign_key = sanitize_sign_key(key or name)
        if not sign_key:
            raise ValueError("A valid sign name is required.")

        existing = self.signs.get(sign_key, {})
        record = {
            "key": sign_key,
            "name": (name or sign_key.replace("_", " ").title()).strip(),
            "tamil": (tamil or "").strip(),
            "description": (description or f"Custom sign: {name.strip()}").strip(),
            "category": (category or "Custom").strip(),
            "emoji": (emoji or "🤟").strip()[:4],
            "hand_mode": "two_hands" if hand_mode == "two_hands" else "one_hand",
            "enabled": existing.get("enabled", True) if enabled is None else bool(enabled),
            "samples": existing.get("samples", []),
            "created_at": existing.get("created_at") or datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.signs[sign_key] = record
        self.save()
        return self._public_record(record)

    def alter_sign(self, key: str, updates: Dict) -> Dict:
        sign_key = sanitize_sign_key(key)
        if sign_key not in self.signs:
            raise KeyError(f"Custom sign '{sign_key}' not found.")
        rec = self.signs[sign_key]
        if "name" in updates and str(updates["name"]).strip():
            rec["name"] = str(updates["name"]).strip()
        if "tamil" in updates:
            rec["tamil"] = str(updates["tamil"]).strip()
        if "description" in updates:
            rec["description"] = str(updates["description"]).strip()
        if "category" in updates and str(updates["category"]).strip():
            rec["category"] = str(updates["category"]).strip()
        if "emoji" in updates and str(updates["emoji"]).strip():
            rec["emoji"] = str(updates["emoji"]).strip()[:4]
        if "hand_mode" in updates:
            rec["hand_mode"] = "two_hands" if updates["hand_mode"] == "two_hands" else "one_hand"
        if "enabled" in updates:
            rec["enabled"] = bool(updates["enabled"])
        rec["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.save()
        return self._public_record(rec)

    def clear_samples(self, key: str) -> Dict:
        sign_key = sanitize_sign_key(key)
        if sign_key not in self.signs:
            raise KeyError(f"Custom sign '{sign_key}' not found.")
        self.signs[sign_key]["samples"] = []
        self.signs[sign_key]["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.save()
        return self._public_record(self.signs[sign_key])

    def delete_last_sample(self, key: str) -> Dict:
        sign_key = sanitize_sign_key(key)
        if sign_key not in self.signs:
            raise KeyError(f"Custom sign '{sign_key}' not found.")
        samples = self.signs[sign_key].get("samples", [])
        if samples:
            samples.pop()
            self.signs[sign_key]["updated_at"] = datetime.now(timezone.utc).isoformat()
            self.save()
        return self._public_record(self.signs[sign_key])

    def add_sample(self, key: str, hands_data: List[Dict], max_samples: int = 25) -> Dict:
        sign_key = sanitize_sign_key(key)
        if sign_key not in self.signs:
            raise KeyError(f"Custom sign '{sign_key}' not found.")

        sig = extract_hand_signature(hands_data)
        if sig is None:
            raise ValueError("No valid hand detected in frame. Keep your hand visible and try again.")

        vec, num_hands = sig
        entry = self.signs[sign_key]
        samples = entry.setdefault("samples", [])
        samples.append({
            "vec": [round(float(x), 5) for x in vec.tolist()],
            "num_hands": int(num_hands),
        })
        if len(samples) > max_samples:
            entry["samples"] = samples[-max_samples:]
        entry["hand_mode"] = "two_hands" if num_hands >= 2 else entry.get("hand_mode", "one_hand")
        entry["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.save()
        return self._public_record(entry)

    def delete_sign(self, key: str) -> bool:
        sign_key = sanitize_sign_key(key)
        if sign_key not in self.signs:
            return False
        del self.signs[sign_key]
        self.save()
        return True

    def list_signs(self) -> List[Dict]:
        return [
            self._public_record(rec)
            for rec in sorted(self.signs.values(), key=lambda r: r.get("name", "").lower())
        ]

    def get_guide_entries(self) -> Dict[str, Dict]:
        return {
            key: {
                "name": rec["name"],
                "description": rec["description"],
                "category": rec.get("category", "Custom"),
                "emoji": rec.get("emoji", "🤟"),
                "tamil": rec.get("tamil", ""),
                "is_custom": True,
                "sample_count": len(rec.get("samples", [])),
            }
            for key, rec in self.signs.items()
        }

    def get_tamil_translations(self) -> Dict[str, str]:
        mapping = {}
        for key, rec in self.signs.items():
            ta = (rec.get("tamil") or "").strip()
            if not ta:
                continue
            mapping[rec["name"]] = ta
            mapping[key.replace("_", " ")] = ta
        return mapping

    def match_hands(
        self,
        hands_data: List[Dict],
        min_similarity: float = 0.965,
        max_l2_dist: float = 0.30,
    ) -> Tuple[Optional[str], float]:
        """
        Match live hand landmarks against saved custom sign templates.
        Requires BOTH high cosine similarity AND low L2 distance so unrelated
        hand shapes (e.g. generic open palm) do not falsely trigger a custom sign.
        """
        if not self.signs:
            return None, 0.0

        sig = extract_hand_signature(hands_data)
        if sig is None:
            return None, 0.0

        query_vec, query_hands = sig
        best_key = None
        best_sim = -1.0
        best_dist = 999.0

        for key, rec in self.signs.items():
            if not rec.get("enabled", True):
                continue
            samples = rec.get("samples", [])
            if not samples:
                continue

            pairs = []
            for sample in samples:
                if int(sample.get("num_hands", 1)) != query_hands:
                    continue
                svec = np.asarray(sample.get("vec", []), dtype=np.float32)
                if svec.shape != query_vec.shape:
                    continue
                sim = float(np.dot(query_vec, svec))
                dist = float(np.linalg.norm(query_vec - svec))
                pairs.append((sim, dist))

            if not pairs:
                continue
            # Use average of top-3 closest samples for robustness
            pairs.sort(key=lambda x: x[0], reverse=True)
            top = pairs[:3]
            avg_sim = float(np.mean([p[0] for p in top]))
            avg_dist = float(np.mean([p[1] for p in top]))
            if avg_sim > best_sim:
                best_sim = avg_sim
                best_dist = avg_dist
                best_key = key

        if best_key is None or best_sim < min_similarity or best_dist > max_l2_dist:
            return None, 0.0

        # Map cosine similarity [min_similarity..1.0] -> confidence [0.75..0.98]
        span = max(1e-4, 1.0 - min_similarity)
        confidence = 0.75 + 0.23 * min(1.0, (best_sim - min_similarity) / span)
        return best_key, round(float(confidence), 3)

    @staticmethod
    def _public_record(rec: Dict) -> Dict:
        return {
            "key": rec["key"],
            "name": rec["name"],
            "tamil": rec.get("tamil", ""),
            "description": rec.get("description", ""),
            "category": rec.get("category", "Custom"),
            "emoji": rec.get("emoji", "🤟"),
            "hand_mode": rec.get("hand_mode", "one_hand"),
            "enabled": bool(rec.get("enabled", True)),
            "sample_count": len(rec.get("samples", [])),
            "created_at": rec.get("created_at", ""),
            "updated_at": rec.get("updated_at", ""),
        }
