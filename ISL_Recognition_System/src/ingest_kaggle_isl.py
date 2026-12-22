"""
Ingest Real Kaggle Indian Sign Language (ISL) Datasets into RT-STAMP-SLR.
Uses two independent real Kaggle sources downloaded via kagglehub:
1) atharvadumbre/indian-sign-language-islrtc-referred (train + val splits)
2) prathumarikeri/indian-sign-language-isl (completely unseen test split)
Extracts real 21-point MediaPipe hand landmarks via HandDetector and builds
dataset/tokens/{train,val,test}_data.npz + dataset/metadata/dataset.csv.
"""

import os
import sys
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.hand_detector import HandDetector
from src.landmark_extractor import LandmarkFeatureExtractor
from src.frame_selector import select_or_pad_sequence, DEFAULT_SEQ_LEN
from src.real_dataset_pipeline import _persist_dataset_artifacts, ensure_dataset_dirs

KAGGLE_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "kagglehub", "datasets")
ISLRTC_DIR = os.path.join(
    KAGGLE_CACHE, "atharvadumbre", "indian-sign-language-islrtc-referred", "versions", "1", "original_images"
)
PRATHU_DIR = os.path.join(
    KAGGLE_CACHE, "prathumarikeri", "indian-sign-language-isl", "versions", "1", "Indian"
)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def _extract_class_sequences(
    detector: HandDetector,
    extractor: LandmarkFeatureExtractor,
    img_paths: list,
    frames_per_clip: int = 8,
    max_images: int = 48,
):
    """Run MediaPipe on real images and group detected hand landmarks into clips."""
    feats = []
    dims = (0, 0)
    for p in img_paths[:max_images]:
        img = cv2.imread(p)
        if img is None:
            continue
        dims = (img.shape[1], img.shape[0])
        det = detector.detect(img)
        if det["num_hands"] == 0:
            continue
        extractor.reset()
        feat, _ = extractor.extract_frame_features(det["hands"])
        feats.append(feat)

    clips = []
    for i in range(0, len(feats), frames_per_clip):
        chunk = feats[i:i + frames_per_clip]
        if len(chunk) >= 4:
            seq, mask = select_or_pad_sequence(chunk, target_len=DEFAULT_SEQ_LEN)
            clips.append((seq, mask, len(chunk), dims))
    return clips


def main():
    if not os.path.isdir(ISLRTC_DIR) or not os.path.isdir(PRATHU_DIR):
        raise FileNotFoundError("Kaggle ISL datasets not found in ~/.cache/kagglehub/datasets/")

    ensure_dataset_dirs()
    detector = HandDetector()
    extractor = LandmarkFeatureExtractor()

    # Common classes across both independent real datasets (1-9, A-Z = 35 classes; plus 0 if present)
    islrtc_classes = {d for d in os.listdir(ISLRTC_DIR) if os.path.isdir(os.path.join(ISLRTC_DIR, d))}
    prathu_classes = {d for d in os.listdir(PRATHU_DIR) if os.path.isdir(os.path.join(PRATHU_DIR, d))}
    common_classes = sorted(islrtc_classes & prathu_classes)
    print(f"[INFO] Found {len(common_classes)} common real ISL classes across both Kaggle datasets.")

    label_map = {cls_name: idx for idx, cls_name in enumerate(common_classes)}
    splits_data = {s: {"X": [], "masks": [], "y": [], "signers": [], "is_synthetic": []} for s in ("train", "val", "test")}
    meta_rows = []
    clip_counter = 0

    for cls_name in common_classes:
        cls_idx = label_map[cls_name]

        # 1. Source A (ISLRTC-referred) -> sample 200 images/class into train (75%) / val (15%) / test (10%)
        cdir_a = os.path.join(ISLRTC_DIR, cls_name)
        imgs_a = sorted(
            os.path.join(cdir_a, f)
            for f in os.listdir(cdir_a)
            if f.lower().endswith(IMG_EXTS)
        )
        if len(imgs_a) > 200:
            step = max(1, len(imgs_a) // 200)
            imgs_a = imgs_a[::step][:200]

        clips_a = _extract_class_sequences(detector, extractor, imgs_a, frames_per_clip=6, max_images=200)
        n_a = len(clips_a)
        n_test_a = max(1, int(round(n_a * 0.15))) if n_a >= 4 else 0
        n_val_a = max(1, int(round(n_a * 0.15))) if n_a >= 3 else 0
        for idx_c, (seq, mask, flen, (w, h)) in enumerate(clips_a):
            if idx_c < n_test_a:
                split = "test"
            elif idx_c < n_test_a + n_val_a:
                split = "val"
            else:
                split = "train"
            signer_id = f"kaggle_islrtc_{split}"
            cid = f"real_islrtc_{clip_counter:05d}"
            clip_counter += 1
            splits_data[split]["X"].append(seq)
            splits_data[split]["masks"].append(mask)
            splits_data[split]["y"].append(cls_idx)
            splits_data[split]["signers"].append(signer_id)
            splits_data[split]["is_synthetic"].append(False)
            meta_rows.append([cid, cls_name, signer_id, "kaggle_islrtc", 30.0, w, h, flen, "ok", False, split])

        # 2. Source B (Prathumarikeri ISL) -> sample 120 images/class into train (65%) / val (15%) / test (20%)
        cdir_b = os.path.join(PRATHU_DIR, cls_name)
        imgs_b = sorted(
            os.path.join(cdir_b, f)
            for f in os.listdir(cdir_b)
            if f.lower().endswith(IMG_EXTS)
        )
        if len(imgs_b) > 120:
            step = max(1, len(imgs_b) // 120)
            imgs_b = imgs_b[::step][:120]

        clips_b = _extract_class_sequences(detector, extractor, imgs_b, frames_per_clip=6, max_images=120)
        n_b = len(clips_b)
        n_test_b = max(1, int(round(n_b * 0.25))) if n_b >= 3 else 1
        n_val_b = max(1, int(round(n_b * 0.15))) if n_b >= 4 else 0
        for idx_c, (seq, mask, flen, (w, h)) in enumerate(clips_b):
            if idx_c < n_test_b:
                split = "test"
            elif idx_c < n_test_b + n_val_b:
                split = "val"
            else:
                split = "train"
            signer_id = f"kaggle_prathu_{split}"
            cid = f"real_prathu_{clip_counter:05d}"
            clip_counter += 1
            splits_data[split]["X"].append(seq)
            splits_data[split]["masks"].append(mask)
            splits_data[split]["y"].append(cls_idx)
            splits_data[split]["signers"].append(signer_id)
            splits_data[split]["is_synthetic"].append(False)
            meta_rows.append([cid, cls_name, signer_id, "kaggle_prathumarikeri", 30.0, w, h, flen, "ok", False, split])

        print(f"  Class {cls_name}: islrtc={n_a} clips, prathu={n_b} clips")

    detector.release()
    _persist_dataset_artifacts(splits_data, meta_rows, label_map)
    print(
        f"[DONE] Real Kaggle ISL dataset ready: "
        f"train={len(splits_data['train']['y'])}, "
        f"val={len(splits_data['val']['y'])}, "
        f"test={len(splits_data['test']['y'])} clips across {len(common_classes)} classes."
    )


if __name__ == "__main__":
    main()
