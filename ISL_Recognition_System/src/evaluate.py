"""
Evaluation & Benchmarking Script for RT-STAMP-SLR.
Evaluates untouched test split across:
- MLP Baseline
- CNN-GRU (FP32 PyTorch)
- CNN-GRU (INT8 Quantized ONNX)
Generates Top-1 accuracy, Precision, Recall, Macro-F1, Confusion Matrix,
Signer-wise accuracy, Inference Latency (ms), FPS, and Model Size (MB).
"""

import json
import os
import sys
import time
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.gesture_tokenizer import FeatureNormalizer
from src.cnn_gru_model import CNNGRUClassifier
from src.mlp_baseline import MLPBaseline
from src.spoter_transformer import SPOTERClassifier
from src.real_dataset_pipeline import TOKENS_DIR, MODELS_DIR

REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
METRICS_DIR = os.path.join(REPORTS_DIR, "metrics")
CM_DIR = os.path.join(REPORTS_DIR, "confusion_matrix")


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, signers: np.ndarray) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    signer_acc = {}
    for s in sorted(set(signers.tolist())):
        idx = (signers == s)
        signer_acc[str(s)] = round(float(np.mean(y_pred[idx] == y_true[idx])), 4)

    return {
        "top1_accuracy": round(acc, 4),
        "precision_macro": round(prec, 4),
        "recall_macro": round(rec, 4),
        "macro_f1": round(f1, 4),
        "signer_wise_accuracy": signer_acc,
    }


def _benchmark_pytorch(model: torch.nn.Module, X: np.ndarray, masks: np.ndarray) -> tuple:
    model.eval()
    # Warmup
    with torch.no_grad():
        _ = model(torch.from_numpy(X[:1]), torch.from_numpy(masks[:1]))

    t0 = time.perf_counter()
    preds = []
    with torch.no_grad():
        for i in range(len(X)):
            logits = model(torch.from_numpy(X[i:i+1]), torch.from_numpy(masks[i:i+1]))
            preds.append(int(torch.argmax(logits, dim=-1).item()))
    elapsed = time.perf_counter() - t0
    avg_ms = (elapsed / max(1, len(X))) * 1000.0
    fps = 1000.0 / max(avg_ms, 1e-3)
    return np.asarray(preds, dtype=np.int64), round(avg_ms, 3), round(fps, 1)


def _benchmark_onnx(onnx_path: str, X: np.ndarray, masks: np.ndarray) -> tuple:
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    # Warmup
    _ = sess.run(None, {"features": X[:1], "mask": masks[:1]})

    t0 = time.perf_counter()
    preds = []
    for i in range(len(X)):
        logits = sess.run(None, {"features": X[i:i+1], "mask": masks[i:i+1]})[0]
        preds.append(int(np.argmax(logits, axis=-1)[0]))
    elapsed = time.perf_counter() - t0
    avg_ms = (elapsed / max(1, len(X))) * 1000.0
    fps = 1000.0 / max(avg_ms, 1e-3)
    return np.asarray(preds, dtype=np.int64), round(avg_ms, 3), round(fps, 1)


def main():
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(CM_DIR, exist_ok=True)

    test_npz = np.load(os.path.join(TOKENS_DIR, "test_data.npz"), allow_pickle=False)
    normalizer = FeatureNormalizer.load(os.path.join(MODELS_DIR, "preprocessing_config.json"))

    X_test = normalizer.transform(test_npz["X"].astype(np.float32), test_npz["masks"].astype(np.float32))
    m_test = test_npz["masks"].astype(np.float32)
    y_test = test_npz["y"].astype(np.int64)
    signers_test = test_npz["signers"]
    is_synthetic = bool(np.any(test_npz["is_synthetic"]))

    with open(os.path.join(MODELS_DIR, "label_map.json"), "r", encoding="utf-8") as f:
        label_map = json.load(f)

    # 1. MLP Baseline
    mlp_path = os.path.join(MODELS_DIR, "checkpoints", "mlp_baseline.pt")
    mlp_ckpt = torch.load(mlp_path, map_location="cpu", weights_only=False)
    mlp = MLPBaseline(mlp_ckpt["input_dim"], mlp_ckpt["num_classes"])
    mlp.load_state_dict(mlp_ckpt["model_state"])
    mlp_preds, mlp_ms, mlp_fps = _benchmark_pytorch(mlp, X_test, m_test)
    mlp_metrics = _compute_metrics(y_test, mlp_preds, signers_test)
    mlp_metrics.update({
        "inference_ms": mlp_ms,
        "fps": mlp_fps,
        "model_size_mb": round(os.path.getsize(mlp_path) / (1024 * 1024), 3),
    })

    # 2. CNN-GRU FP32
    cnn_path = os.path.join(MODELS_DIR, "checkpoints", "cnn_gru_best.pt")
    cnn_ckpt = torch.load(cnn_path, map_location="cpu", weights_only=False)
    cnn = CNNGRUClassifier(cnn_ckpt["input_dim"], cnn_ckpt["num_classes"])
    cnn.load_state_dict(cnn_ckpt["model_state"])
    cnn_preds, cnn_ms, cnn_fps = _benchmark_pytorch(cnn, X_test, m_test)
    cnn_metrics = _compute_metrics(y_test, cnn_preds, signers_test)
    cnn_metrics.update({
        "inference_ms": cnn_ms,
        "fps": cnn_fps,
        "model_size_mb": round(os.path.getsize(cnn_path) / (1024 * 1024), 3),
        "calibrated_threshold": cnn_ckpt.get("confidence_threshold", 0.65),
    })

    # 3. CNN-GRU INT8 Quantized ONNX (if available)
    int8_path = os.path.join(MODELS_DIR, "exported", "cnn_gru_int8.onnx")
    int8_metrics = None
    if os.path.exists(int8_path):
        int8_preds, int8_ms, int8_fps = _benchmark_onnx(int8_path, X_test, m_test)
        int8_metrics = _compute_metrics(y_test, int8_preds, signers_test)
        int8_metrics.update({
            "inference_ms": int8_ms,
            "fps": int8_fps,
            "model_size_mb": round(os.path.getsize(int8_path) / (1024 * 1024), 3),
        })

    # 4. SPOTER Transformer (maty-bohacek/spoter)
    spoter_path = os.path.join(MODELS_DIR, "checkpoints", "spoter_best.pt")
    spoter_metrics = None
    spoter = None
    if os.path.exists(spoter_path):
        spoter_ckpt = torch.load(spoter_path, map_location="cpu", weights_only=False)
        spoter = SPOTERClassifier(spoter_ckpt["input_dim"], spoter_ckpt["num_classes"])
        spoter.load_state_dict(spoter_ckpt["model_state"])
        spoter_preds, spoter_ms, spoter_fps = _benchmark_pytorch(spoter, X_test, m_test)
        spoter_metrics = _compute_metrics(y_test, spoter_preds, signers_test)
        spoter_metrics.update({
            "inference_ms": spoter_ms,
            "fps": spoter_fps,
            "model_size_mb": round(os.path.getsize(spoter_path) / (1024 * 1024), 3),
        })

    # 5. Weighted 3-Model Ensemble (SPOTER + MLP + CNN-GRU)
    ens_metrics = None
    ens_cfg_path = os.path.join(MODELS_DIR, "ensemble_config.json")
    if spoter is not None and os.path.exists(ens_cfg_path):
        with open(ens_cfg_path, "r", encoding="utf-8") as f:
            ens_cfg = json.load(f)
        w = ens_cfg["weights"]
        mlp.eval()
        cnn.eval()
        spoter.eval()

        t0 = time.perf_counter()
        ens_preds = []
        with torch.no_grad():
            for i in range(len(X_test)):
                tx = torch.from_numpy(X_test[i:i+1])
                tm = torch.from_numpy(m_test[i:i+1])
                p_s = torch.softmax(spoter(tx, tm), dim=-1).numpy()[0]
                p_m = torch.softmax(mlp(tx, tm), dim=-1).numpy()[0]
                p_c = torch.softmax(cnn(tx, tm), dim=-1).numpy()[0]
                blend = w["spoter"] * p_s + w["mlp"] * p_m + w["cnn_gru"] * p_c
                ens_preds.append(int(np.argmax(blend)))
        elapsed = time.perf_counter() - t0
        ens_ms = (elapsed / max(1, len(X_test))) * 1000.0
        ens_fps = 1000.0 / max(ens_ms, 1e-3)
        ens_preds_arr = np.asarray(ens_preds, dtype=np.int64)
        ens_metrics = _compute_metrics(y_test, ens_preds_arr, signers_test)
        ens_metrics.update({
            "inference_ms": round(ens_ms, 3),
            "fps": round(ens_fps, 1),
            "model_size_mb": round(
                (os.path.getsize(mlp_path) + os.path.getsize(cnn_path) + os.path.getsize(spoter_path)) / (1024 * 1024),
                3,
            ),
            "weights": w,
            "calibrated_threshold": ens_cfg.get("confidence_threshold", 0.65),
        })

    # Confusion Matrix (use best model: ensemble if available)
    cm_preds = ens_preds_arr if ens_metrics is not None else cnn_preds
    cm = confusion_matrix(y_test, cm_preds).tolist()
    with open(os.path.join(CM_DIR, "cnn_gru_confusion.json"), "w", encoding="utf-8") as f:
        json.dump({"labels": label_map["id_to_label"], "matrix": cm}, f, indent=2)

    report = {
        "dataset_type": "synthetic_bootstrap" if is_synthetic else "real_signer_recordings",
        "is_synthetic_test": is_synthetic,
        "test_clips": int(len(y_test)),
        "num_classes": int(label_map["num_classes"]),
        "test_signers": sorted(set(signers_test.tolist())),
        "models": {
            "mlp_baseline": mlp_metrics,
            "cnn_gru_fp32": cnn_metrics,
            "cnn_gru_int8_onnx": int8_metrics,
            "spoter_transformer": spoter_metrics,
            "ensemble_3model": ens_metrics,
        },
    }

    report_path = os.path.join(METRICS_DIR, "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
