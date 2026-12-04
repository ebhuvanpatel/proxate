"""In-memory face detection, quality assessment, alignment, and SFace embedding pipeline.

Strictly processes all webcam frames in RAM (`numpy.ndarray`)—never writes images to disk.
"""

from __future__ import annotations

import base64
import binascii
from typing import Any, Optional

import cv2
import numpy as np

try:
    import config
except ImportError:
    from backend import config

from .crypto_utils import decrypt_bytes, encrypt_bytes
from .models import (
    get_detector,
    get_detector_lock,
    get_recognizer,
    get_recognizer_lock,
)

EMBEDDING_DIM = 128


def decode_base64_frame(image_b64: str) -> np.ndarray:
    """Decode a base64 string or data URL directly into an in-memory BGR ndarray."""
    if not isinstance(image_b64, str) or not image_b64.strip():
        raise ValueError("Image payload must be a non-empty base64 string")

    raw_str = image_b64.strip()
    if "," in raw_str and raw_str.lower().startswith("data:"):
        raw_str = raw_str.split(",", 1)[1]

    try:
        image_bytes = base64.b64decode(raw_str, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 image encoding: {exc}") from exc

    if not image_bytes:
        raise ValueError("Decoded image payload is empty")

    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0 or frame.ndim != 3:
        raise ValueError("Unable to decode image bytes into a valid color frame")

    return frame


def _assess_face_quality(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    det_confidence: float,
) -> dict[str, Any]:
    """Evaluate face crop size, Laplacian sharpness, and brightness."""
    img_h, img_w = frame.shape[:2]
    x, y, w, h = bbox

    too_small = w < config.MIN_FACE_SIZE_PX or h < config.MIN_FACE_SIZE_PX

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + max(0, w))
    y2 = min(img_h, y + max(0, h))

    if x2 <= x1 or y2 <= y1:
        return {
            "passed": False,
            "too_small": True,
            "too_blurry": True,
            "poor_lighting": True,
            "blur_score": 0.0,
            "brightness": 0.0,
            "quality_score": 0.0,
            "flags": ["too_small", "too_blurry", "poor_lighting"],
        }

    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    too_blurry = blur_score < config.MIN_BLUR_VARIANCE
    poor_lighting = (
        brightness < config.MIN_BRIGHTNESS or brightness > config.MAX_BRIGHTNESS
    )

    flags: list[str] = []
    if too_small:
        flags.append("too_small")
    if too_blurry:
        flags.append("too_blurry")
    if poor_lighting:
        flags.append("poor_lighting")

    # Normalized composite quality score in [0, 1] for golden-sample selection
    size_score = min(1.0, min(w, h) / 160.0)
    blur_norm = min(1.0, blur_score / max(config.MIN_BLUR_VARIANCE * 2.5, 1.0))
    # Ideal brightness near mid-range (~130)
    light_dist = abs(brightness - 130.0) / 130.0
    light_norm = max(0.0, 1.0 - light_dist)
    quality_score = round(
        0.35 * det_confidence + 0.25 * size_score + 0.25 * blur_norm + 0.15 * light_norm,
        4,
    )

    return {
        "passed": len(flags) == 0,
        "too_small": too_small,
        "too_blurry": too_blurry,
        "poor_lighting": poor_lighting,
        "blur_score": round(blur_score, 2),
        "brightness": round(brightness, 2),
        "quality_score": quality_score,
        "flags": flags,
    }


def detect_faces(frame: np.ndarray) -> list[dict[str, Any]]:
    """Detect faces with YuNet and compute landmarks and quality flags in memory."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Frame must be a non-empty numpy array")

    img_h, img_w = frame.shape[:2]
    detector = get_detector()

    with get_detector_lock():
        detector.setInputSize((img_w, img_h))
        _, raw_faces = detector.detect(frame)

    if raw_faces is None or len(raw_faces) == 0:
        return []

    results: list[dict[str, Any]] = []
    for face_row in raw_faces:
        x, y, w, h = (int(round(v)) for v in face_row[0:4])
        det_conf = float(face_row[14])

        landmarks = {
            "right_eye": [round(float(face_row[4]), 1), round(float(face_row[5]), 1)],
            "left_eye": [round(float(face_row[6]), 1), round(float(face_row[7]), 1)],
            "nose": [round(float(face_row[8]), 1), round(float(face_row[9]), 1)],
            "mouth_right": [round(float(face_row[10]), 1), round(float(face_row[11]), 1)],
            "mouth_left": [round(float(face_row[12]), 1), round(float(face_row[13]), 1)],
        }

        quality = _assess_face_quality(frame, (x, y, w, h), det_conf)
        results.append(
            {
                "bbox": [x, y, w, h],
                "landmarks": landmarks,
                "confidence": round(det_conf, 4),
                "quality": quality,
                "face_row": face_row.astype(np.float32),
            }
        )

    # Sort largest/most-confident faces first
    results.sort(
        key=lambda item: (item["bbox"][2] * item["bbox"][3], item["confidence"]),
        reverse=True,
    )
    return results


def serialize_detection(detection: dict[str, Any]) -> dict[str, Any]:
    """Return JSON-safe detection metadata without the internal numpy face_row."""
    return {
        "bbox": detection["bbox"],
        "landmarks": detection["landmarks"],
        "confidence": detection["confidence"],
        "quality": detection["quality"],
    }


def extract_embedding(frame: np.ndarray, face_row: np.ndarray) -> np.ndarray:
    """Align face crop using YuNet landmarks and extract L2-normalized 128-D SFace vector."""
    if frame is None or frame.size == 0:
        raise ValueError("Frame must be a non-empty numpy array")
    if face_row is None or len(face_row) < 15:
        raise ValueError("Invalid YuNet face detection row")

    recognizer = get_recognizer()
    row_f32 = np.asarray(face_row, dtype=np.float32).reshape(1, -1)

    with get_recognizer_lock():
        aligned_crop = recognizer.alignCrop(frame, row_f32[0])
        feature = recognizer.feature(aligned_crop)

    vec = np.asarray(feature, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = (vec / norm).astype(np.float32)
    return vec


def compute_cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Compute cosine similarity between two face embedding vectors."""
    v1 = np.asarray(emb1, dtype=np.float32).reshape(-1)
    v2 = np.asarray(emb2, dtype=np.float32).reshape(-1)

    if v1.shape != v2.shape:
        raise ValueError(f"Embedding shape mismatch: {v1.shape} vs {v2.shape}")

    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0.0:
        return 0.0

    similarity = float(np.dot(v1, v2) / denom)
    return max(-1.0, min(1.0, similarity))


def encrypt_embedding(
    embedding: np.ndarray,
    key_b64: Optional[str] = None,
) -> bytes:
    """Serialize a 128-D float32 embedding to bytes and encrypt with BIOMETRIC_ENCRYPTION_KEY."""
    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vec.shape[0] != EMBEDDING_DIM:
        raise ValueError(f"Expected {EMBEDDING_DIM}-D embedding, got {vec.shape[0]}")

    key = key_b64 if key_b64 is not None else config.BIOMETRIC_ENCRYPTION_KEY
    return encrypt_bytes(vec.tobytes(), key)


def decrypt_embedding(
    token: bytes,
    key_b64: Optional[str] = None,
) -> np.ndarray:
    """Decrypt a stored ciphertext BLOB back into a 128-D float32 numpy vector."""
    key = key_b64 if key_b64 is not None else config.BIOMETRIC_ENCRYPTION_KEY
    raw_bytes = decrypt_bytes(token, key)
    vec = np.frombuffer(raw_bytes, dtype=np.float32).copy()
    if vec.shape[0] != EMBEDDING_DIM:
        raise ValueError(
            f"Decrypted embedding has {vec.shape[0]} floats, expected {EMBEDDING_DIM}"
        )
    return vec
