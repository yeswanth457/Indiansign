"""
Dataset & Signer-Independent Split Pipeline for RT-STAMP-SLR.
Supports:
1) Real video clips in dataset/raw/<sign_class>/<signer_id>/*.mp4 (via MediaPipe HandDetector)
2) Clearly-tagged synthetic/bootstrap landmark sequences (is_synthetic=True) for pipeline
   verification when raw CISLR video clips have not been downloaded yet.
"""

import csv
import json
import os
import sys
from typing import Dict, List, Tuple
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.gesture_recognizer import GESTURE_GUIDE
from src.landmark_extractor import LandmarkFeatureExtractor, FEATURE_DIM, NUM_LANDMARKS
from src.frame_selector import select_or_pad_sequence, DEFAULT_SEQ_LEN

DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
RAW_DIR = os.path.join(DATASET_DIR, "raw")
LANDMARKS_DIR = os.path.join(DATASET_DIR, "landmarks")
TOKENS_DIR = os.path.join(DATASET_DIR, "tokens")
METADATA_DIR = os.path.join(DATASET_DIR, "metadata")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def ensure_dataset_dirs():
    for d in [
        RAW_DIR,
        LANDMARKS_DIR,
        TOKENS_DIR,
        METADATA_DIR,
        os.path.join(DATASET_DIR, "train"),
        os.path.join(DATASET_DIR, "val"),
        os.path.join(DATASET_DIR, "test"),
        MODELS_DIR,
        os.path.join(MODELS_DIR, "checkpoints"),
        os.path.join(MODELS_DIR, "exported"),
    ]:
        os.makedirs(d, exist_ok=True)


def _generate_canonical_hand(
    rng: np.random.Generator,
    extended_fingers: Tuple[int, int, int, int, int],
    center_xy: Tuple[float, float],
    scale: float,
    t_norm: float,
    motion_vec: Tuple[float, float],
) -> List[List[float]]:
    """Generate anatomically plausible 21x3 hand landmarks for a finger configuration."""
    cx = center_xy[0] + motion_vec[0] * (t_norm - 0.5)
    cy = center_xy[1] + motion_vec[1] * (t_norm - 0.5)
    lm = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    lm[0] = [cx, cy, 0.0]

    # Thumb (1..4)
    thumb_ext = extended_fingers[0]
    for j in range(1, 5):
        angle = -0.7 if thumb_ext else -0.2
        reach = (0.04 * j * scale) * (1.0 if thumb_ext else 0.45)
        lm[j] = [cx + reach * np.cos(angle), cy + reach * np.sin(angle), -0.01 * j]

    # Index(5..8), Middle(9..12), Ring(13..16), Pinky(17..20)
    x_offsets = [-0.045, -0.015, 0.015, 0.045]
    for f_idx, is_ext in enumerate(extended_fingers[1:], start=1):
        base = 1 + f_idx * 4
        x_off = x_offsets[f_idx - 1] * scale
        for j in range(4):
            if is_ext:
                y_off = -(0.045 + 0.032 * j) * scale
            else:
                # Curled back toward palm
                y_off = -(0.045 + (0.018 if j == 1 else -0.012 * (j - 1))) * scale
            lm[base + j] = [cx + x_off, cy + y_off, -0.008 * j]

    # Small natural jitter
    lm += rng.normal(0.0, 0.003, size=lm.shape).astype(np.float32)
    return lm.tolist()


def _sign_prototype(class_idx: int) -> Dict:
    """Deterministic spatial + temporal prototype per ISL sentence class."""
    two_handed = (class_idx % 5 == 0)
    # 5-bit finger pattern + motion direction
    patterns = [
        (1, 1, 1, 1, 1),  # Open palm
        (0, 0, 0, 0, 0),  # Fist
        (0, 1, 0, 0, 0),  # Index
        (0, 1, 1, 0, 0),  # Two fingers
        (0, 1, 1, 1, 0),  # Three fingers
        (0, 1, 1, 1, 1),  # Four fingers
        (1, 0, 0, 0, 1),  # Shaka
        (1, 1, 0, 0, 1),  # I love you
        (1, 0, 0, 0, 0),  # Thumb
        (0, 0, 0, 0, 1),  # Pinky
    ]
    pat = patterns[class_idx % len(patterns)]
    motions = [
        (0.0, 0.0),
        (0.14, 0.0),
        (-0.14, 0.0),
        (0.0, -0.14),
        (0.0, 0.14),
        (0.10, -0.10),
    ]
    mot = motions[(class_idx // len(patterns)) % len(motions)]
    return {"fingers": pat, "two_handed": two_handed, "motion": mot}


def build_signer_split_map(signer_ids: List[str]) -> Dict[str, str]:
    """Assign each signer_id strictly to train, val, or test (no signer overlap)."""
    unique = sorted(set(signer_ids))
    if len(unique) < 3:
        raise ValueError("At least 3 distinct signers are required for signer-independent splitting.")
    n = len(unique)
    n_test = max(1, int(round(n * 0.2)))
    n_val = max(1, int(round(n * 0.2)))
    n_train = max(1, n - n_test - n_val)
    split_map = {}
    for i, s in enumerate(unique):
        if i < n_train:
            split_map[s] = "train"
        elif i < n_train + n_val:
            split_map[s] = "val"
        else:
            split_map[s] = "test"
    return split_map


def build_dataset_from_raw(seq_len: int = DEFAULT_SEQ_LEN) -> Tuple[bool, str]:
    """Scan dataset/raw/<sign_class>/<signer_id>/*.mp4 and extract MediaPipe landmarks."""
    if not os.path.isdir(RAW_DIR):
        return False, "No dataset/raw directory found."

    video_records = []
    for sign_class in sorted(os.listdir(RAW_DIR)):
        class_dir = os.path.join(RAW_DIR, sign_class)
        if not os.path.isdir(class_dir):
            continue
        for signer_id in sorted(os.listdir(class_dir)):
            signer_dir = os.path.join(class_dir, signer_id)
            if not os.path.isdir(signer_dir):
                continue
            for fname in sorted(os.listdir(signer_dir)):
                if fname.lower().endswith(VIDEO_EXTS):
                    video_records.append((sign_class, signer_id, os.path.join(signer_dir, fname)))

    if not video_records:
        return False, "No video clips found in dataset/raw/<sign_class>/<signer_id>/."

    import cv2
    from modules.hand_detector import HandDetector

    ensure_dataset_dirs()
    detector = HandDetector()
    extractor = LandmarkFeatureExtractor()

    classes = sorted({r[0] for r in video_records})
    label_map = {cls_name: idx for idx, cls_name in enumerate(classes)}
    split_map = build_signer_split_map([r[1] for r in video_records])

    splits_data = {s: {"X": [], "masks": [], "y": [], "signers": [], "is_synthetic": []} for s in ("train", "val", "test")}
    meta_rows = []

    for clip_idx, (sign_class, signer_id, vpath) in enumerate(video_records):
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            meta_rows.append([f"clip_{clip_idx:05d}", sign_class, signer_id, vpath, 0, 0, 0, 0, "corrupted", False, "rejected"])
            continue

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        extractor.reset()
        frame_feats = []
        valid_hand_frames = 0
        total_frames = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            total_frames += 1
            det = detector.detect(frame)
            if det["num_hands"] > 0:
                valid_hand_frames += 1
            feat, _ = extractor.extract_frame_features(det["hands"])
            frame_feats.append(feat)
        cap.release()

        if total_frames < 5 or valid_hand_frames == 0:
            meta_rows.append([f"clip_{clip_idx:05d}", sign_class, signer_id, vpath, round(fps, 2), width, height, total_frames, "no_hands", False, "rejected"])
            continue

        seq, mask = select_or_pad_sequence(frame_feats, target_len=seq_len)
        split = split_map[signer_id]
        clip_id = f"clip_{clip_idx:05d}"

        splits_data[split]["X"].append(seq)
        splits_data[split]["masks"].append(mask)
        splits_data[split]["y"].append(label_map[sign_class])
        splits_data[split]["signers"].append(signer_id)
        splits_data[split]["is_synthetic"].append(False)

        meta_rows.append([clip_id, sign_class, signer_id, "real_video", round(fps, 2), width, height, total_frames, "ok", False, split])

    detector.release()
    _persist_dataset_artifacts(splits_data, meta_rows, label_map)
    return True, f"Processed {len(meta_rows)} real video clips across {len(label_map)} classes."


def build_bootstrap_dataset(
    classes: List[str] = None,
    signers_per_split: Tuple[int, int, int] = (5, 2, 2),
    clips_per_signer_per_class: int = 2,
    seq_len: int = DEFAULT_SEQ_LEN,
    seed: int = 42,
) -> str:
    """
    Generate a clearly-tagged synthetic/bootstrap landmark dataset (is_synthetic=True)
    with strict signer-independent splits so the CNN-GRU vs MLP pipeline can be
    trained, validated, and evaluated end-to-end.
    """
    ensure_dataset_dirs()
    rng = np.random.default_rng(seed)

    if classes is None:
        classes = sorted(GESTURE_GUIDE["sentence"].keys())
    label_map = {cls_name: idx for idx, cls_name in enumerate(classes)}

    n_train_s, n_val_s, n_test_s = signers_per_split
    total_signers = n_train_s + n_val_s + n_test_s
    signer_ids = [f"signer_{i+1:02d}" for i in range(total_signers)]
    split_map = {}
    for i, s in enumerate(signer_ids):
        if i < n_train_s:
            split_map[s] = "train"
        elif i < n_train_s + n_val_s:
            split_map[s] = "val"
        else:
            split_map[s] = "test"

    extractor = LandmarkFeatureExtractor()
    splits_data = {s: {"X": [], "masks": [], "y": [], "signers": [], "is_synthetic": []} for s in ("train", "val", "test")}
    meta_rows = []
    clip_counter = 0

    for signer_id in signer_ids:
        split = split_map[signer_id]
        # Signer-specific scale & offset to test signer generalization
        signer_scale = float(rng.uniform(0.88, 1.12))
        signer_dx = float(rng.uniform(-0.04, 0.04))
        signer_dy = float(rng.uniform(-0.04, 0.04))

        for sign_class in classes:
            cls_idx = label_map[sign_class]
            proto = _sign_prototype(cls_idx)

            for _ in range(clips_per_signer_per_class):
                clip_len = int(rng.integers(20, 36))
                extractor.reset()
                frame_feats = []

                for f_idx in range(clip_len):
                    t_norm = f_idx / max(1, clip_len - 1)
                    hands = []
                    r_lm = _generate_canonical_hand(
                        rng,
                        proto["fingers"],
                        (0.62 + signer_dx, 0.55 + signer_dy),
                        signer_scale,
                        t_norm,
                        proto["motion"],
                    )
                    hands.append({"label": "Right", "confidence": 0.95, "landmarks": r_lm})

                    if proto["two_handed"]:
                        l_lm = _generate_canonical_hand(
                            rng,
                            proto["fingers"],
                            (0.38 + signer_dx, 0.55 + signer_dy),
                            signer_scale,
                            t_norm,
                            (-proto["motion"][0], proto["motion"][1]),
                        )
                        hands.append({"label": "Left", "confidence": 0.94, "landmarks": l_lm})

                    feat, _ = extractor.extract_frame_features(hands)
                    frame_feats.append(feat)

                seq, mask = select_or_pad_sequence(frame_feats, target_len=seq_len)
                clip_id = f"syn_{clip_counter:05d}"
                clip_counter += 1

                splits_data[split]["X"].append(seq)
                splits_data[split]["masks"].append(mask)
                splits_data[split]["y"].append(cls_idx)
                splits_data[split]["signers"].append(signer_id)
                splits_data[split]["is_synthetic"].append(True)

                meta_rows.append([
                    clip_id, sign_class, signer_id, "synthetic_bootstrap",
                    30.0, 480, 480, clip_len, "ok", True, split,
                ])

    _persist_dataset_artifacts(splits_data, meta_rows, label_map)
    return f"Generated {clip_counter} synthetic bootstrap clips across {len(classes)} classes and {total_signers} signers."


def _persist_dataset_artifacts(splits_data: Dict, meta_rows: List[List], label_map: Dict[str, int]):
    ensure_dataset_dirs()

    # 1. Save label_map.json
    label_map_path = os.path.join(MODELS_DIR, "label_map.json")
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_classes": len(label_map),
                "label_to_id": label_map,
                "id_to_label": {str(v): k for k, v in label_map.items()},
            },
            f,
            indent=2,
        )

    # 2. Save metadata/dataset.csv
    meta_path = os.path.join(METADATA_DIR, "dataset.csv")
    headers = [
        "clip_id", "sign_class", "signer_id", "source", "fps",
        "width", "height", "frame_count", "quality_status", "is_synthetic", "split",
    ]
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(meta_rows)

    # 3. Save per-split manifest.csv and NPZ tokens
    for split in ("train", "val", "test"):
        sdata = splits_data[split]
        X = np.asarray(sdata["X"], dtype=np.float32) if sdata["X"] else np.zeros((0, DEFAULT_SEQ_LEN, FEATURE_DIM), dtype=np.float32)
        masks = np.asarray(sdata["masks"], dtype=np.float32) if sdata["masks"] else np.zeros((0, DEFAULT_SEQ_LEN), dtype=np.float32)
        y = np.asarray(sdata["y"], dtype=np.int64) if sdata["y"] else np.zeros((0,), dtype=np.int64)
        signers = np.asarray(sdata["signers"], dtype=str)
        is_syn = np.asarray(sdata["is_synthetic"], dtype=bool)

        npz_path = os.path.join(TOKENS_DIR, f"{split}_data.npz")
        np.savez_compressed(npz_path, X=X, masks=masks, y=y, signers=signers, is_synthetic=is_syn)

        manifest_path = os.path.join(DATASET_DIR, split, "manifest.csv")
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for row in meta_rows:
                if row[-1] == split:
                    writer.writerow(row)


if __name__ == "__main__":
    ok, msg = build_dataset_from_raw()
    if ok:
        print(f"[RAW] {msg}")
    else:
        print(f"[INFO] {msg} Building clearly-tagged synthetic bootstrap dataset...")
        print(build_bootstrap_dataset())
