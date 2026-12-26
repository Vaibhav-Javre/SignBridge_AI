"""
SignBridge Python Backend - Ultra Low-Latency ML Engine
Integrated with MediaPipe Hand Landmarker (RunningMode.VIDEO)
and Random Forest Classifier trained on HaGRID.

Features:
- vision.RunningMode.VIDEO with continuous temporal tracking (~10ms detection)
- Exact model feature extraction: scale = np.max(np.abs(points))
- High-speed 256x192 processing (zero-resize when client captures at 256x192)
- Precomputed leaf-probability lookup for ~1.6ms single-pass Random Forest inference
- Dual payload support: raw binary image/jpeg (fastest) and JSON base64
"""

import os
import time
import base64
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import joblib
import numpy as np
import threading
from flask import Flask, request, jsonify
from flask_cors import CORS

try:
    import mediapipe as mp  # type: ignore
    from mediapipe.tasks import python  # type: ignore
    from mediapipe.tasks.python import vision  # type: ignore
except ImportError:
    mp = None  # type: ignore
    python = None  # type: ignore
    vision = None  # type: ignore

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Configuration and Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")
RF_MODEL_PATH = os.path.join(MODELS_DIR, "signbridge_random_forest.pkl")
HAND_MODEL_PATH = os.path.join(MODELS_DIR, "hand_landmarker.task")

PROCESS_WIDTH = 256
PROCESS_HEIGHT = 192

# Global Model holders and thread-safety lock
model = None
rf_trees_data = None
rf_classes = None
detector = None
timestamp_ms = 0
inference_lock = threading.Lock()


def build_fast_rf_lookup(rf_model):
    """Precompute normalized leaf class probabilities for each tree to avoid joblib/sklearn per-call overhead."""
    rf_model.n_jobs = 1
    trees_data = []
    for estimator in rf_model.estimators_:
        tree = estimator.tree_
        vals = tree.value[:, 0, :].astype(np.float64, copy=True)
        sums = vals.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        trees_data.append((tree.apply, vals / sums))
    classes = [str(c) for c in rf_model.classes_]
    return trees_data, classes


def fast_predict_proba(X):
    """Exact probability average across trees using precomputed leaf distributions (~1.6ms vs ~90ms)."""
    n_classes = len(rf_classes)
    acc = np.zeros(n_classes, dtype=np.float64)
    for apply_fn, leaf_probs in rf_trees_data:
        acc += leaf_probs[apply_fn(X)[0]]
    return acc / len(rf_trees_data)


print("=" * 60)
print("[SignBridge] Loading Random Forest Classifier...")
if os.path.exists(RF_MODEL_PATH):
    model = joblib.load(RF_MODEL_PATH)
    rf_trees_data, rf_classes = build_fast_rf_lookup(model)
    # Warm up RF lookup path
    _ = fast_predict_proba(np.zeros((1, 42), dtype=np.float32))
    print(f"[SignBridge] Random Forest loaded successfully. Classes: {len(rf_classes)} (Fast Tree Lookup Ready)")
else:
    print(f"[SignBridge] ERROR: Model not found at {RF_MODEL_PATH}")

print("[SignBridge] Loading MediaPipe HandLandmarker (RunningMode.VIDEO)...")
if os.path.exists(HAND_MODEL_PATH) and python is not None:
    base_options = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector = vision.HandLandmarker.create_from_options(options)
    print("[SignBridge] MediaPipe HandLandmarker loaded successfully in VIDEO mode.")

    # Warmup
    try:
        dummy = np.zeros((PROCESS_HEIGHT, PROCESS_WIDTH, 3), dtype=np.uint8)
        mp_dummy = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy)
        timestamp_ms = int(time.perf_counter() * 1000)
        detector.detect_for_video(mp_dummy, timestamp_ms)
        print("[SignBridge] MediaPipe warm-up complete.")
    except Exception as e:
        print(f"[SignBridge] Warm-up note: {e}")
else:
    print(f"[SignBridge] ERROR: Hand landmarker task not found at {HAND_MODEL_PATH}")

print("=" * 60)


def extract_features_from_hand(hand_landmarks):
    """
    Exact feature extraction matching model training:
    1. Wrist-relative translation
    2. Scale normalization: scale = np.max(np.abs(points))
    3. Flatten into (1, 42) float32 features
    """
    points = np.array(
        [[lm.x, lm.y] for lm in hand_landmarks],
        dtype=np.float32
    )

    # Wrist-relative translation
    points -= points[0]

    # Scale normalization
    scale = np.max(np.abs(points))
    if scale > 0:
        points /= scale

    return points.reshape(1, -1)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online" if (model is not None and detector is not None) else "degraded",
        "service": "SignBridge Ultra-Fast ML Engine",
        "rf_model_loaded": model is not None,
        "mediapipe_loaded": detector is not None,
        "mode": "VIDEO_STREAM",
        "classes_count": len(rf_classes) if rf_classes is not None else 0,
        "classes": rf_classes if rf_classes is not None else []
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    global timestamp_ms
    start_time = time.perf_counter()

    if model is None or detector is None or rf_trees_data is None:
        return jsonify({"error": "ML models are not loaded on the server."}), 503

    try:
        # 1. Decode image from either raw binary JPEG (fastest) or JSON base64
        content_type = (request.content_type or "").lower()
        if content_type.startswith("image/") or content_type == "application/octet-stream":
            img_bytes = request.get_data()
            if not img_bytes:
                return jsonify({"error": "Empty binary image payload"}), 400
        else:
            data = request.get_json(silent=True)
            if not data or "image" not in data:
                return jsonify({"error": "Missing 'image' in payload"}), 400
            img_b64 = data["image"]
            if "," in img_b64:
                img_b64 = img_b64.split(",", 1)[1]
            img_bytes = base64.b64decode(img_b64)

        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Failed to decode image"}), 400

        # Skip resize if client already sent 256x192
        h, w = frame.shape[:2]
        if w != PROCESS_WIDTH or h != PROCESS_HEIGHT:
            small_frame = cv2.resize(frame, (PROCESS_WIDTH, PROCESS_HEIGHT), interpolation=cv2.INTER_LINEAR)
        else:
            small_frame = frame

        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small)

        # Thread-safe monotonic timestamp + MediaPipe tracking
        with inference_lock:
            current_ts = int(time.perf_counter() * 1000)
            if current_ts <= timestamp_ms:
                timestamp_ms += 1
            else:
                timestamp_ms = current_ts
            result = detector.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
            return jsonify({
                "gesture": "no_gesture",
                "confidence": 0.0,
                "text": "No Hand Detected",
                "landmarks": None,
                "bbox": None,
                "latency_ms": latency_ms
            })

        hand = result.hand_landmarks[0]
        landmarks_2d = [[round(lm.x, 4), round(lm.y, 4)] for lm in hand]

        # Calculate Bounding Box
        xs = [lm.x for lm in hand]
        ys = [lm.y for lm in hand]
        pad = 0.04
        bbox = [
            round(max(0.0, min(xs) - pad), 4),
            round(max(0.0, min(ys) - pad), 4),
            round(min(1.0, max(xs) + pad), 4),
            round(min(1.0, max(ys) + pad), 4)
        ]

        # Extract normalized 42 features and run fast Random Forest lookup
        X = extract_features_from_hand(hand)
        probabilities = fast_predict_proba(X)
        best_index = int(np.argmax(probabilities))
        predicted_gesture = rf_classes[best_index]
        confidence = float(probabilities[best_index])

        latency_ms = round((time.perf_counter() - start_time) * 1000, 1)

        return jsonify({
            "gesture": predicted_gesture,
            "confidence": round(confidence, 3),
            "text": predicted_gesture.replace("_", " ").upper(),
            "landmarks": landmarks_2d,
            "bbox": bbox,
            "latency_ms": latency_ms
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n[SignBridge] Starting Ultra-Fast Server on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, threaded=True, debug=False)
