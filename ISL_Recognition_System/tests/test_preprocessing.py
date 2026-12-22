import numpy as np
from src.landmark_extractor import LandmarkFeatureExtractor, FEATURE_DIM
from src.frame_selector import select_or_pad_sequence, DEFAULT_SEQ_LEN


def test_missing_hand_explicit_mask():
    ext = LandmarkFeatureExtractor()
    feat, meta = ext.extract_frame_features([])
    assert feat.shape == (FEATURE_DIM,)
    assert meta["left_valid"] == 0.0
    assert meta["right_valid"] == 0.0
    assert np.all(feat == 0.0)


def test_two_hand_feature_dimensions():
    ext = LandmarkFeatureExtractor()
    dummy_lm = [[0.5 + 0.01 * i, 0.5 - 0.01 * i, 0.0] for i in range(21)]
    dict_lm = [{"x": 0.5 + 0.01 * i, "y": 0.5 - 0.01 * i, "z": 0.0} for i in range(21)]
    hands = [
        {"label": "Left", "confidence": 0.9, "landmarks": dummy_lm},
        {"label": "Right", "confidence": 0.95, "landmarks": dict_lm},
    ]
    feat, meta = ext.extract_frame_features(hands)
    assert feat.shape == (FEATURE_DIM,)
    assert meta["both_valid"] == 1.0


def test_sequence_padding_and_sampling():
    short = [np.ones(FEATURE_DIM, dtype=np.float32) for _ in range(10)]
    seq, mask = select_or_pad_sequence(short, target_len=DEFAULT_SEQ_LEN)
    assert seq.shape == (DEFAULT_SEQ_LEN, FEATURE_DIM)
    assert mask.sum() == 10.0

    long = [np.ones(FEATURE_DIM, dtype=np.float32) for _ in range(50)]
    seq2, mask2 = select_or_pad_sequence(long, target_len=DEFAULT_SEQ_LEN)
    assert seq2.shape == (DEFAULT_SEQ_LEN, FEATURE_DIM)
    assert mask2.sum() == float(DEFAULT_SEQ_LEN)
