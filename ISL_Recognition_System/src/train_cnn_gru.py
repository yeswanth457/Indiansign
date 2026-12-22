"""
Training & Quantized Export Pipeline for RT-STAMP-SLR.
1. Fits FeatureNormalizer strictly on training split.
2. Trains MLPBaseline and CNNGRUClassifier with early stopping on validation macro-F1.
3. Calibrates confidence threshold on validation split (never test split).
4. Exports CNN-GRU FP32 ONNX and INT8 quantized ONNX models.
"""

import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.gesture_tokenizer import FeatureNormalizer
from src.cnn_gru_model import CNNGRUClassifier
from src.mlp_baseline import MLPBaseline
from src.spoter_transformer import SPOTERClassifier
from src.landmark_extractor import FEATURE_DIM
from src.frame_selector import DEFAULT_SEQ_LEN
from src.real_dataset_pipeline import (
    TOKENS_DIR, MODELS_DIR, build_dataset_from_raw, build_bootstrap_dataset
)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_splits():
    train_npz = os.path.join(TOKENS_DIR, "train_data.npz")
    if not os.path.exists(train_npz):
        ok, _ = build_dataset_from_raw()
        if not ok:
            print("[INFO] No raw videos found; generating clearly-tagged bootstrap dataset...")
            print(build_bootstrap_dataset())

    data = {}
    for split in ("train", "val", "test"):
        d = np.load(os.path.join(TOKENS_DIR, f"{split}_data.npz"), allow_pickle=False)
        data[split] = {
            "X": d["X"].astype(np.float32),
            "masks": d["masks"].astype(np.float32),
            "y": d["y"].astype(np.int64),
            "signers": d["signers"],
            "is_synthetic": d["is_synthetic"],
        }

    with open(os.path.join(MODELS_DIR, "label_map.json"), "r", encoding="utf-8") as f:
        label_map = json.load(f)

    return data, label_map


def _augment_batch(bx: torch.Tensor, bm: torch.Tensor) -> tuple:
    """
    Landmark-aware augmentation applied strictly to training batches:
    - Mild Gaussian coordinate jitter (simulates MediaPipe tracking noise)
    - Small random amplitude scaling (simulates hand-size/distance variance)
    - Mild random frame dropout (improves robustness to brief occlusion)
    """
    noise = torch.randn_like(bx) * 0.04
    scale = (0.92 + 0.16 * torch.rand((bx.size(0), 1, 1), device=bx.device))
    x_aug = (bx * scale + noise) * bm.unsqueeze(-1)

    # Drop up to ~8% of valid frames randomly, never dropping all frames
    keep_prob = torch.rand_like(bm)
    m_aug = torch.where((keep_prob > 0.08) | (bm < 0.5), bm, torch.zeros_like(bm))
    empty_rows = m_aug.sum(dim=1) < 1.0
    if empty_rows.any():
        m_aug[empty_rows] = bm[empty_rows]
    x_aug = x_aug * m_aug.unsqueeze(-1)
    return x_aug, m_aug


def train_model(
    model: nn.Module,
    X_train: np.ndarray,
    m_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    m_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1e-3,
    model_name: str = "model",
    use_augmentation: bool = True,
):
    device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    train_ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(m_train),
        torch.from_numpy(y_train),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    best_f1 = -1.0
    best_state = None
    best_val_probs = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, bm, by in train_loader:
            if use_augmentation:
                bx, bm = _augment_batch(bx, bm)
            optimizer.zero_grad()
            logits = model(bx, bm)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * bx.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vx = torch.from_numpy(X_val)
            vm = torch.from_numpy(m_val)
            vlogits = model(vx, vm)
            vprobs = torch.softmax(vlogits, dim=-1).numpy()
            vpreds = np.argmax(vprobs, axis=1)
            val_f1 = float(f1_score(y_val, vpreds, average="macro", zero_division=0))
            val_acc = float(np.mean(vpreds == y_val))

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_val_probs = vprobs.copy()

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            avg_loss = total_loss / max(1, len(X_train))
            print(f"[{model_name}] Epoch {epoch:02d}/{epochs} | train_loss={avg_loss:.4f} | val_acc={val_acc:.3f} | val_macro_f1={val_f1:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_f1, best_val_probs


def optimize_ensemble_weights(
    probs_spoter: np.ndarray,
    probs_mlp: np.ndarray,
    probs_cnn: np.ndarray,
    y_val: np.ndarray,
) -> tuple:
    """Grid-search optimal ensemble weights strictly on the validation set."""
    best_weights = (0.45, 0.35, 0.20)
    best_f1 = -1.0
    best_probs = None

    for w_s in (0.2, 0.3, 0.4, 0.5, 0.6):
        for w_m in (0.1, 0.2, 0.3, 0.4, 0.5):
            w_c = round(1.0 - w_s - w_m, 2)
            if w_c < 0.05 or w_c > 0.6:
                continue
            blend = w_s * probs_spoter + w_m * probs_mlp + w_c * probs_cnn
            preds = np.argmax(blend, axis=1)
            score = float(f1_score(y_val, preds, average="macro", zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_weights = (round(w_s, 2), round(w_m, 2), round(w_c, 2))
                best_probs = blend

    return best_weights, best_f1, best_probs


def calibrate_confidence_threshold(val_probs: np.ndarray, y_val: np.ndarray) -> float:
    """Select confidence threshold on validation split (never test split)."""
    confs = np.max(val_probs, axis=1)
    preds = np.argmax(val_probs, axis=1)
    best_thresh = 0.65
    best_score = -1.0

    for th in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        accepted = confs >= th
        coverage = float(np.mean(accepted))
        if coverage < 0.5:
            continue
        acc_on_accepted = float(np.mean(preds[accepted] == y_val[accepted]))
        score = acc_on_accepted * (0.7 + 0.3 * coverage)
        if score > best_score:
            best_score = score
            best_thresh = th
    return float(best_thresh)


def export_onnx_and_quantize(model: nn.Module, seq_len: int, feature_dim: int):
    exported_dir = os.path.join(MODELS_DIR, "exported")
    os.makedirs(exported_dir, exist_ok=True)
    fp32_path = os.path.join(exported_dir, "cnn_gru_fp32.onnx")
    int8_path = os.path.join(exported_dir, "cnn_gru_int8.onnx")

    model.eval()
    dummy_x = torch.randn(1, seq_len, feature_dim, dtype=torch.float32)
    dummy_m = torch.ones(1, seq_len, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_x, dummy_m),
        fp32_path,
        input_names=["features", "mask"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "mask": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"[EXPORT] Saved FP32 ONNX model: {fp32_path}")

    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(
            model_input=fp32_path,
            model_output=int8_path,
            weight_type=QuantType.QInt8,
        )
        print(f"[EXPORT] Saved INT8 quantized ONNX model: {int8_path}")
    except Exception as exc:
        print(f"[WARN] ONNX INT8 quantization skipped: {exc}")


def main():
    set_seed(42)
    data, label_map = load_splits()
    num_classes = int(label_map["num_classes"])
    seq_len = int(data["train"]["X"].shape[1]) if len(data["train"]["X"]) else DEFAULT_SEQ_LEN
    feature_dim = int(data["train"]["X"].shape[2]) if len(data["train"]["X"]) else FEATURE_DIM

    # Fit normalizer strictly on training split
    normalizer = FeatureNormalizer().fit(data["train"]["X"], data["train"]["masks"])
    norm_path = os.path.join(MODELS_DIR, "preprocessing_config.json")
    normalizer.save(norm_path, seq_len=seq_len, feature_dim=feature_dim)

    X_train = normalizer.transform(data["train"]["X"], data["train"]["masks"])
    X_val = normalizer.transform(data["val"]["X"], data["val"]["masks"])

    # 1. Train MLP Baseline
    mlp = MLPBaseline(input_dim=feature_dim, num_classes=num_classes)
    mlp, mlp_f1, mlp_val_probs = train_model(
        mlp,
        X_train, data["train"]["masks"], data["train"]["y"],
        X_val, data["val"]["masks"], data["val"]["y"],
        epochs=45, lr=1.5e-3, model_name="MLP-Baseline",
    )
    mlp_ckpt = os.path.join(MODELS_DIR, "checkpoints", "mlp_baseline.pt")
    torch.save({
        "model_state": mlp.state_dict(),
        "input_dim": feature_dim,
        "num_classes": num_classes,
        "seq_len": seq_len,
        "val_macro_f1": mlp_f1,
    }, mlp_ckpt)

    # 2. Train CNN-GRU Hybrid
    cnn_gru = CNNGRUClassifier(input_dim=feature_dim, num_classes=num_classes)
    cnn_gru, cnn_f1, cnn_val_probs = train_model(
        cnn_gru,
        X_train, data["train"]["masks"], data["train"]["y"],
        X_val, data["val"]["masks"], data["val"]["y"],
        epochs=60, lr=1.5e-3, model_name="CNN-GRU",
    )
    calibrated_thresh = calibrate_confidence_threshold(cnn_val_probs, data["val"]["y"])
    is_syn = bool(np.any(data["train"]["is_synthetic"])) if len(data["train"]["is_synthetic"]) else True
    cnn_ckpt = os.path.join(MODELS_DIR, "checkpoints", "cnn_gru_best.pt")
    torch.save({
        "model_state": cnn_gru.state_dict(),
        "input_dim": feature_dim,
        "num_classes": num_classes,
        "seq_len": seq_len,
        "val_macro_f1": cnn_f1,
        "confidence_threshold": calibrated_thresh,
        "is_synthetic": is_syn,
    }, cnn_ckpt)

    print(f"[DONE] Saved checkpoints. Val Macro-F1: MLP={mlp_f1:.3f}, CNN-GRU={cnn_f1:.3f}, Calibrated Threshold={calibrated_thresh:.2f}")
    export_onnx_and_quantize(cnn_gru, seq_len=seq_len, feature_dim=feature_dim)

    # 3. Train SPOTER Pose Transformer (maty-bohacek/spoter)
    spoter = SPOTERClassifier(input_dim=feature_dim, num_classes=num_classes)
    spoter, spoter_f1, spoter_val_probs = train_model(
        spoter,
        X_train, data["train"]["masks"], data["train"]["y"],
        X_val, data["val"]["masks"], data["val"]["y"],
        epochs=55, lr=1e-3, model_name="SPOTER-Transformer",
    )
    spoter_ckpt = os.path.join(MODELS_DIR, "checkpoints", "spoter_best.pt")
    torch.save({
        "model_state": spoter.state_dict(),
        "input_dim": feature_dim,
        "num_classes": num_classes,
        "seq_len": seq_len,
        "val_macro_f1": spoter_f1,
    }, spoter_ckpt)
    print(f"[DONE] Saved SPOTER Transformer checkpoint. Val Macro-F1={spoter_f1:.3f}")

    # 4. Optimize 3-Model Weighted Ensemble on validation split (never test split)
    ens_weights, ens_f1, ens_val_probs = optimize_ensemble_weights(
        spoter_val_probs, mlp_val_probs, cnn_val_probs, data["val"]["y"]
    )
    ens_thresh = calibrate_confidence_threshold(ens_val_probs, data["val"]["y"])
    ens_config_path = os.path.join(MODELS_DIR, "ensemble_config.json")
    with open(ens_config_path, "w", encoding="utf-8") as f:
        json.dump({
            "weights": {
                "spoter": ens_weights[0],
                "mlp": ens_weights[1],
                "cnn_gru": ens_weights[2],
            },
            "val_macro_f1": round(ens_f1, 4),
            "confidence_threshold": ens_thresh,
            "smoothing_window": 5,
        }, f, indent=2)
    print(f"[ENSEMBLE] Weights={ens_weights} | Val Macro-F1={ens_f1:.3f} | Threshold={ens_thresh:.2f}")


if __name__ == "__main__":
    main()
