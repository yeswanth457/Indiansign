"""
Flask REST API Backend for RT-STAMP-SLR (Indian Sign Language Recognition System).
Integrates MediaPipe HandDetector, CNN-GRU Spatiotemporal Inference Engine,
Geometric Landmark Recognizer, EarlyDecisionGate, SentenceFormer, TTSEngine,
SessionLogger, Dataset Collector, On-Demand Training, and BIS Compliance.
"""

import os
import sys

# Limit OpenMP / MKL / OpenCV thread pools to prevent Windows thread/memory exhaustion
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import base64
import threading
import time
import numpy as np
import cv2
import torch
from flask import Flask, request, jsonify
from flask_cors import CORS

cv2.setNumThreads(1)
torch.set_num_threads(1)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config
from modules.hand_detector import HandDetector
from modules.gesture_recognizer import GestureRecognizer, GESTURE_GUIDE
from modules.sentence_former import SentenceFormer
from modules.tts_engine import TTSEngine
from modules.logger import SessionLogger
from src.inference_engine import CNNGRUInferenceEngine
from src.early_decision import EarlyDecisionGate
from src.redis_store import RedisStateStore
from src.custom_signs import CustomSignStore
from src.real_dataset_pipeline import (
    RAW_DIR,
    VIDEO_EXTS,
    build_dataset_from_raw,
    build_bootstrap_dataset,
)
from src import train_cnn_gru, evaluate as eval_module

try:
    from modules.bis_compliance import (
        SafetyMonitor,
        ResourceManager,
        get_compliance_info,
    )
    BIS_AVAILABLE = True
except ImportError:
    BIS_AVAILABLE = False

app = Flask(__name__)
CORS(app)

_state_lock = threading.Lock()
_train_lock = threading.Lock()

_components = {
    "hand_detector": None,
    "gesture_recognizer": None,
    "cnn_gru_engine": None,
    "hybrid_gate": None,
    "redis_store": None,
    "custom_signs": None,
    "sentence_former": None,
    "tts_engine": None,
    "logger": None,
    "safety_monitor": None,
    "resource_manager": None,
    "init_error": None,
}


def _ensure_initialized():
    """Initialize CV, CNN-GRU, NLP, TTS, and BIS compliance components once."""
    if _components["hand_detector"] is not None:
        return True
    try:
        if BIS_AVAILABLE and _components["safety_monitor"] is None:
            _components["safety_monitor"] = SafetyMonitor()
            _components["resource_manager"] = ResourceManager()
            _components["safety_monitor"].report_info(
                "BackendAPI",
                "Initializing RT-STAMP-SLR Web API components",
                {"standards": ["IS 13252", "IS 16333"]},
            )

        _components["hand_detector"] = HandDetector()
        _components["gesture_recognizer"] = GestureRecognizer()
        _components["cnn_gru_engine"] = CNNGRUInferenceEngine()
        _components["redis_store"] = RedisStateStore()
        _components["custom_signs"] = CustomSignStore()
        _components["hybrid_gate"] = EarlyDecisionGate(
            confidence_threshold=0.65,
            min_sequence_len=1,
            sustained_required=2,
            cooldown_seconds=1.2,
        )
        _components["sentence_former"] = SentenceFormer()
        _components["tts_engine"] = TTSEngine()
        _sync_custom_translations()
        _components["logger"] = SessionLogger()

        if _components["resource_manager"]:
            _components["resource_manager"].register("hand_detector", _components["hand_detector"])
            _components["resource_manager"].register("tts_engine", _components["tts_engine"])

        _components["init_error"] = None
        return True
    except Exception as exc:
        _components["init_error"] = str(exc)
        if _components["safety_monitor"]:
            _components["safety_monitor"].report_error("BackendAPI", exc, recoverable=False)
        return False


def _decode_base64_image(data_url: str):
    if not data_url:
        return None
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _encode_base64_image(frame) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _active_model_label(engine: CNNGRUInferenceEngine) -> str:
    if not engine or not engine.model_loaded:
        return "Geometric Classifier"
    if not engine.is_synthetic_model:
        return "Ensemble (SPOTER + MLP + CNN-GRU)" if engine.ensemble_active else "CNN-GRU (Real Kaggle ISL)"
    return "Hybrid (CNN-GRU + Geometric)"


def _sync_custom_translations():
    """Register custom sign Tamil translations with TTSEngine and SentenceFormer."""
    cstore = _components.get("custom_signs")
    tts = _components.get("tts_engine")
    former = _components.get("sentence_former")
    if not cstore:
        return
    if tts and "ta" in tts.translations:
        for en, ta in cstore.get_tamil_translations().items():
            tts.translations["ta"][en] = ta
    if former:
        for rec in cstore.list_signs():
            former.word_map[rec["key"]] = rec["name"]


def _invalidate_config_cache():
    rstore = _components.get("redis_store")
    if rstore and rstore.connected and rstore.client is not None:
        try:
            rstore.client.delete("isl:config")
        except Exception:
            pass
    elif rstore:
        rstore._mem_cache.pop("isl:config", None)


@app.route("/api/health", methods=["GET"])
def health():
    ready = _ensure_initialized()
    engine = _components.get("cnn_gru_engine")
    rstore = _components.get("redis_store")
    telemetry = rstore.get_telemetry() if rstore else {"backend": "Unavailable", "connected": False}
    status_code = 200 if ready else 503
    return jsonify({
        "status": "ok" if ready else "degraded",
        "app": config.APP_NAME,
        "version": config.APP_VERSION,
        "bis_compliance": BIS_AVAILABLE,
        "cnn_gru_loaded": bool(engine and engine.model_loaded),
        "is_synthetic_model": bool(engine and engine.is_synthetic_model),
        "model_type": _active_model_label(engine),
        "redis_connected": bool(telemetry.get("connected")),
        "redis_backend": telemetry.get("backend"),
        "redis_telemetry": telemetry,
        "error": _components["init_error"],
    }), status_code


@app.route("/api/config", methods=["GET"])
def get_config():
    _ensure_initialized()
    rstore = _components.get("redis_store")
    if rstore:
        cached = rstore.get_json("isl:config")
        if cached is not None:
            return jsonify(cached)

    merged_sentence = dict(GESTURE_GUIDE.get("sentence", {}))
    cstore = _components.get("custom_signs")
    if cstore:
        merged_sentence.update(cstore.get_guide_entries())

    merged_guide = {
        "sentence": merged_sentence,
        "alphabet": GESTURE_GUIDE.get("alphabet", {}),
        "numbers": GESTURE_GUIDE.get("numbers", {}),
    }

    payload = {
        "app_name": config.APP_NAME,
        "version": config.APP_VERSION,
        "modes": [
            {"id": config.MODE_SENTENCE, "label": "Sentence Mode"},
            {"id": config.MODE_ALPHABET, "label": "Alphabet Mode"},
            {"id": config.MODE_NUMBERS, "label": "Numbers Mode"},
        ],
        "languages": list(config.LANGUAGES.keys()),
        "gesture_guide": merged_guide,
        "custom_signs": cstore.list_signs() if cstore else [],
        "buffer_duration": config.GESTURE_BUFFER_DURATION,
    }
    if rstore:
        rstore.set_json("isl:config", payload, ttl_seconds=600)
    return jsonify(payload)


@app.route("/api/detect", methods=["POST"])
def detect():
    if not _ensure_initialized():
        return jsonify({"error": _components["init_error"] or "Backend not initialized"}), 503

    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image")
    mode = payload.get("mode", config.MODE_SENTENCE)
    engine_mode = payload.get("engine_mode", "auto")
    is_recording = bool(payload.get("recording", False))
    return_annotated = bool(payload.get("annotated", True))
    is_demo_frame = bool(payload.get("is_demo", False))

    frame = _decode_base64_image(image_data)
    if frame is None:
        return jsonify({"error": "Invalid or missing image payload"}), 400

    t_start = time.perf_counter()
    with _state_lock:
        detector = _components["hand_detector"]
        recognizer = _components["gesture_recognizer"]
        engine = _components["cnn_gru_engine"]
        hybrid_gate = _components["hybrid_gate"]
        former = _components["sentence_former"]

        det_result = detector.detect(frame)
        hands = det_result["hands"]
        num_hands = det_result["num_hands"]

        # Real Kaggle checkpoint covers 1-9 & A-Z (Alphabet + Numbers modes).
        # Sentence mode uses the 29-class geometric + temporal recognizer unless trained on real sentence clips.
        has_sentence_labels = any(lbl in ("HELLO", "GOOD", "THANK_YOU") for lbl in engine.id_to_label.values())
        use_pure_cnn = (
            engine.model_loaded
            and not is_demo_frame
            and not engine.is_synthetic_model
            and (
                (mode in (config.MODE_ALPHABET, config.MODE_NUMBERS) and engine_mode in ("auto", "cnn_gru"))
                or (mode == config.MODE_SENTENCE and has_sentence_labels and engine_mode in ("auto", "cnn_gru"))
            )
        )

        use_hybrid = (
            mode == config.MODE_SENTENCE
            and engine.model_loaded
            and not is_demo_frame
            and engine_mode == "auto"
            and (engine.is_synthetic_model or not has_sentence_labels)
        )

        # Check user-defined custom sign templates first when in Sentence mode
        cstore = _components.get("custom_signs")
        custom_key, custom_conf = (None, 0.0)
        if cstore and mode == config.MODE_SENTENCE and engine_mode in ("auto", "custom"):
            custom_key, custom_conf = cstore.match_hands(hands)

        if custom_key and custom_conf >= 0.75:
            decision = hybrid_gate.evaluate(
                num_hands=num_hands,
                buffer_len=max(1, len(engine.buffer)),
                predicted_sign=custom_key,
                confidence=custom_conf,
            )
            gesture = decision["sign"] if decision["sign"] != "UNKNOWN" else None
            confidence = float(decision["confidence"])
            camera_state = decision["state"]
            decision_reason = f"Custom sign match ({decision['reason']})"
            model_type = "Custom Sign Matcher"
            buffer_length = len(engine.buffer)
            fps = engine.smoothed_fps
            inf_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            accepted = bool(decision["accepted"])
        elif engine_mode == "custom":
            camera_state = "NO HAND" if num_hands == 0 else "UNKNOWN"
            gesture = None
            confidence = 0.0
            decision_reason = "No hand detected" if num_hands == 0 else "No matching custom sign sample yet"
            model_type = "Custom Sign Matcher"
            buffer_length = len(engine.buffer)
            fps = engine.smoothed_fps
            inf_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            accepted = False
        elif use_pure_cnn:
            decision = engine.process_hands(hands)
            gesture = decision["sign"] if decision["sign"] != "UNKNOWN" else None
            confidence = float(decision["confidence"])
            camera_state = decision["state"]
            decision_reason = decision["reason"]
            model_type = "CNN-GRU (Real Kaggle ISL)"
            buffer_length = decision["buffer_length"]
            fps = decision["fps"]
            inf_ms = decision["inference_ms"]
            accepted = bool(decision["accepted"])
        elif use_hybrid:
            # Update CNN-GRU buffer & FPS diagnostics while verifying with 21-landmark geometric classifier
            cnn_dec = engine.process_hands(hands)
            if recognizer.mode.value != mode:
                recognizer.set_mode(mode)
            geo_res = recognizer.recognize(hands)
            geo_gesture = geo_res.get("gesture")
            geo_conf = float(geo_res.get("confidence") or 0.0)

            if geo_gesture and geo_conf >= 0.70:
                pred_sign, pred_conf = geo_gesture, geo_conf
            elif cnn_dec["sign"] and cnn_dec["sign"] != "UNKNOWN":
                pred_sign, pred_conf = cnn_dec["sign"], float(cnn_dec["confidence"])
            else:
                pred_sign, pred_conf = None, max(geo_conf, float(cnn_dec["confidence"]))

            decision = hybrid_gate.evaluate(
                num_hands=num_hands,
                buffer_len=max(1, len(engine.buffer)),
                predicted_sign=pred_sign,
                confidence=pred_conf,
            )
            gesture = decision["sign"] if decision["sign"] != "UNKNOWN" else None
            confidence = float(decision["confidence"])
            camera_state = decision["state"]
            decision_reason = decision["reason"]
            model_type = "Hybrid (CNN-GRU + Geometric)"
            buffer_length = cnn_dec["buffer_length"]
            fps = cnn_dec["fps"]
            inf_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            accepted = bool(decision["accepted"])
        else:
            if recognizer.mode.value != mode:
                recognizer.set_mode(mode)
            rec_result = recognizer.recognize(hands)
            raw_gesture = rec_result.get("gesture")
            confidence = float(rec_result.get("confidence") or 0.0)
            inf_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            fps = 0.0
            buffer_length = len(engine.buffer)
            model_type = f"Geometric ({mode})"

            if num_hands == 0:
                camera_state = "NO HAND"
                gesture = None
                decision_reason = "No hand detected"
                accepted = False
            elif not raw_gesture or confidence < 0.65:
                camera_state = "UNKNOWN"
                gesture = None
                decision_reason = "Not recognised (low confidence — keep signing)"
                accepted = False
            else:
                camera_state = "PREDICTING"
                gesture = raw_gesture
                decision_reason = "Confirmed"
                accepted = True

        if is_recording and former.is_recording and gesture and accepted:
            former.add_gesture(gesture, confidence, mode=mode)

        progress = former.get_recording_progress()
        annotated_b64 = _encode_base64_image(det_result["frame"]) if return_annotated else ""

        hands_summary = [
            {
                "label": h["label"],
                "confidence": round(float(h["confidence"]), 3),
                "landmarks": h["landmarks"],
            }
            for h in hands
        ]

        rstore = _components.get("redis_store")
        telemetry = None
        if rstore:
            rstore.push_landmark_frame("default", {
                "ts": round(time.time(), 3),
                "num_hands": num_hands,
                "gesture": gesture,
                "confidence": round(confidence, 3),
            })
            rstore.record_telemetry(inf_ms)
            telemetry = rstore.get_telemetry()

        return jsonify({
            "gesture": gesture,
            "confidence": round(confidence, 3),
            "mode": mode,
            "num_hands": num_hands,
            "hands": hands_summary,
            "annotated_image": annotated_b64,
            "recording": former.is_recording,
            "recording_progress": progress,
            "confirmed_gestures": list(former.confirmed_gestures),
            "camera_state": camera_state,
            "decision_reason": decision_reason,
            "accepted": accepted,
            "model_type": model_type,
            "buffer_length": buffer_length,
            "inference_ms": inf_ms,
            "fps": fps,
            "redis_telemetry": telemetry,
        })


@app.route("/api/recording/start", methods=["POST"])
def start_recording():
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503
    with _state_lock:
        _components["sentence_former"].start_recording()
        _components["cnn_gru_engine"].reset_buffer()
        _components["hybrid_gate"].reset()
    return jsonify({"recording": True, "duration": config.GESTURE_BUFFER_DURATION})


@app.route("/api/recording/stop", methods=["POST"])
def stop_recording():
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503

    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", config.MODE_SENTENCE)
    language = payload.get("language", "English")

    with _state_lock:
        former = _components["sentence_former"]
        former.stop_recording()
        sentence = former.form_sentence()
        gestures = list(former.confirmed_gestures)
        if sentence or gestures:
            _components["logger"].log_recognition(
                mode=mode,
                language=language,
                gestures=gestures,
                output=sentence,
                confidence=0.9 if gestures else 0.0,
            )
        stats = _components["logger"].get_session_stats()

    return jsonify({
        "recording": False,
        "sentence": sentence,
        "gestures": gestures,
        "stats": stats,
    })


@app.route("/api/recording/clear", methods=["POST"])
def clear_recording():
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503
    with _state_lock:
        _components["sentence_former"].clear()
        _components["cnn_gru_engine"].reset_buffer()
        _components["hybrid_gate"].reset()
    return jsonify({"cleared": True})


@app.route("/api/dataset/status", methods=["GET"])
def dataset_status():
    """Return summary of collected real signer clips in dataset/raw/."""
    classes = {}
    signers = set()
    total_clips = 0
    if os.path.isdir(RAW_DIR):
        for cls_name in sorted(os.listdir(RAW_DIR)):
            cdir = os.path.join(RAW_DIR, cls_name)
            if not os.path.isdir(cdir):
                continue
            cls_count = 0
            for sname in sorted(os.listdir(cdir)):
                sdir = os.path.join(cdir, sname)
                if not os.path.isdir(sdir):
                    continue
                clips = [f for f in os.listdir(sdir) if f.lower().endswith(VIDEO_EXTS)]
                if clips:
                    signers.add(sname)
                    cls_count += len(clips)
            if cls_count > 0:
                classes[cls_name] = cls_count
                total_clips += cls_count

    return jsonify({
        "total_real_clips": total_clips,
        "total_signers": len(signers),
        "classes": classes,
        "ready_for_real_training": len(classes) >= 2 and len(signers) >= 3,
    })


@app.route("/api/dataset/record_clip", methods=["POST"])
def record_training_clip():
    """Save a sequence of browser-captured frames as a real .mp4 clip under dataset/raw/."""
    payload = request.get_json(silent=True) or {}
    sign_class = (payload.get("sign_class") or "").strip().upper()
    signer_id = (payload.get("signer_id") or "signer_real_01").strip()
    frames_b64 = payload.get("frames") or []

    if not sign_class or not signer_id or len(frames_b64) < 6:
        return jsonify({"error": "sign_class, signer_id, and at least 6 frames are required"}), 400

    # Sanitize folder names
    safe_class = "".join(ch for ch in sign_class if ch.isalnum() or ch == "_")
    safe_signer = "".join(ch for ch in signer_id if ch.isalnum() or ch in ("_", "-"))
    target_dir = os.path.join(RAW_DIR, safe_class, safe_signer)
    os.makedirs(target_dir, exist_ok=True)

    decoded = [f for f in (_decode_base64_image(b) for b in frames_b64) if f is not None]
    if len(decoded) < 6:
        return jsonify({"error": "Could not decode enough valid frames"}), 400

    h, w = decoded[0].shape[:2]
    clip_name = f"clip_{int(time.time() * 1000)}.mp4"
    clip_path = os.path.join(target_dir, clip_name)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(clip_path, fourcc, 15.0, (w, h))
    for fr in decoded:
        if fr.shape[:2] != (h, w):
            fr = cv2.resize(fr, (w, h))
        writer.write(fr)
    writer.release()

    return jsonify({
        "saved": True,
        "sign_class": safe_class,
        "signer_id": safe_signer,
        "frames_written": len(decoded),
        "path": os.path.relpath(clip_path, PROJECT_ROOT),
    })


@app.route("/api/train", methods=["POST"])
def run_training_pipeline():
    """Run dataset pipeline, CNN-GRU + MLP training, evaluation, and hot-reload model."""
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503
    if not _train_lock.acquire(blocking=False):
        return jsonify({"error": "Training already in progress"}), 409

    try:
        ok, msg = build_dataset_from_raw()
        if not ok:
            msg = build_bootstrap_dataset()
        train_cnn_gru.main()
        eval_module.main()

        with _state_lock:
            _components["cnn_gru_engine"]._try_load_artifacts()
            _components["cnn_gru_engine"].reset_buffer()

        report_path = os.path.join(PROJECT_ROOT, "reports", "metrics", "evaluation_report.json")
        report = None
        if os.path.exists(report_path):
            with open(report_path, "r", encoding="utf-8") as f:
                report = json.load(f)

        return jsonify({
            "status": "completed",
            "dataset_message": msg,
            "model_type": _active_model_label(_components["cnn_gru_engine"]),
            "report": report,
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        _train_lock.release()


@app.route("/api/translate", methods=["POST"])
def translate_text():
    """Translate an English sentence into Tamil using Redis cache + TTSEngine."""
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503

    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    language = payload.get("language", "Tamil")
    if not text:
        return jsonify({"original": "", "translated": "", "language": language})

    tts = _components["tts_engine"]
    rstore = _components.get("redis_store")
    cache_key = f"isl:tts:{language}:{text}"
    translated = rstore.get_json(cache_key) if rstore else None
    if translated is None:
        translated = tts.translate(text, language)
        if rstore:
            rstore.set_json(cache_key, translated, ttl_seconds=3600)
    return jsonify({"original": text, "translated": translated, "language": language})


@app.route("/api/speak", methods=["POST"])
def speak():
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503

    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    language = payload.get("language", "English")
    if not text:
        return jsonify({"error": "Text is required"}), 400

    tts = _components["tts_engine"]
    rstore = _components.get("redis_store")
    cache_key = f"isl:tts:{language}:{text}"
    translated = rstore.get_json(cache_key) if rstore else None
    if translated is None:
        translated = tts.translate(text, language)
        if rstore:
            rstore.set_json(cache_key, translated, ttl_seconds=3600)
    tts.speak(text, language)
    return jsonify({
        "original": text,
        "translated": translated,
        "language": language,
    })


@app.route("/api/logs", methods=["GET"])
def get_logs():
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503
    logger = _components["logger"]
    return jsonify({
        "entries": logger.get_recent_entries(20),
        "stats": logger.get_session_stats(),
    })


@app.route("/api/compliance", methods=["GET"])
def get_compliance():
    if not BIS_AVAILABLE:
        return jsonify({"available": False})
    _ensure_initialized()
    sm = _components["safety_monitor"]
    return jsonify({
        "available": True,
        "info": get_compliance_info(),
        "health": sm.health_check() if sm else {},
        "audit_trail": sm.get_audit_trail(20) if sm else [],
    })


@app.route("/api/custom_signs", methods=["GET"])
def list_custom_signs():
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503
    return jsonify({"signs": _components["custom_signs"].list_signs()})


@app.route("/api/custom_signs", methods=["POST"])
def upsert_custom_sign():
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    if not name:
        return jsonify({"error": "Sign name is required"}), 400
    try:
        record = _components["custom_signs"].upsert_sign(
            name=name,
            tamil=payload.get("tamil", ""),
            description=payload.get("description", ""),
            category=payload.get("category", "Custom"),
            emoji=payload.get("emoji", "🤟"),
            hand_mode=payload.get("hand_mode", "one_hand"),
            key=payload.get("key"),
        )
        _sync_custom_translations()
        _invalidate_config_cache()
        return jsonify({"saved": True, "sign": record})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/custom_signs/<sign_key>/sample", methods=["POST"])
def capture_custom_sign_sample(sign_key):
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503
    payload = request.get_json(silent=True) or {}
    frame = _decode_base64_image(payload.get("image"))
    if frame is None:
        return jsonify({"error": "Invalid or missing image payload"}), 400
    try:
        with _state_lock:
            det = _components["hand_detector"].detect(frame)
            if det["num_hands"] == 0:
                return jsonify({"error": "No hand detected in frame. Show your sign clearly and retry."}), 400
            record = _components["custom_signs"].add_sample(sign_key, det["hands"])
        _invalidate_config_cache()
        return jsonify({"saved": True, "sign": record, "num_hands": det["num_hands"]})
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/custom_signs/<sign_key>", methods=["PATCH"])
def alter_custom_sign(sign_key):
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503
    payload = request.get_json(silent=True) or {}
    try:
        record = _components["custom_signs"].alter_sign(sign_key, payload)
        _sync_custom_translations()
        _invalidate_config_cache()
        return jsonify({"updated": True, "sign": record})
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404


@app.route("/api/custom_signs/<sign_key>/samples", methods=["DELETE"])
def clear_custom_sign_samples(sign_key):
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503
    try:
        record = _components["custom_signs"].clear_samples(sign_key)
        _invalidate_config_cache()
        return jsonify({"cleared": True, "sign": record})
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404


@app.route("/api/custom_signs/<sign_key>/samples/last", methods=["DELETE"])
def delete_last_custom_sign_sample(sign_key):
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503
    try:
        record = _components["custom_signs"].delete_last_sample(sign_key)
        _invalidate_config_cache()
        return jsonify({"deleted": True, "sign": record})
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404


@app.route("/api/custom_signs/<sign_key>", methods=["DELETE"])
def delete_custom_sign(sign_key):
    if not _ensure_initialized():
        return jsonify({"error": "Backend not initialized"}), 503
    deleted = _components["custom_signs"].delete_sign(sign_key)
    if not deleted:
        return jsonify({"error": f"Custom sign '{sign_key}' not found"}), 404
    _invalidate_config_cache()
    return jsonify({"deleted": True, "key": sign_key})


@app.route("/api/evaluation", methods=["GET"])
def get_evaluation():
    report_path = os.path.join(PROJECT_ROOT, "reports", "metrics", "evaluation_report.json")
    if not os.path.exists(report_path):
        return jsonify({"available": False})
    with open(report_path, "r", encoding="utf-8") as f:
        return jsonify({"available": True, "report": json.load(f)})


if __name__ == "__main__":
    port = int(os.environ.get("BACKEND_PORT") or os.environ.get("PORT") or 5000)
    host = os.environ.get("BACKEND_HOST", "127.0.0.1")
    _ensure_initialized()
    app.run(host=host, port=port, debug=False, threaded=True)
