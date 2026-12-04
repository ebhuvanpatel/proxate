"""In-memory face detection, CLAHE normalization, pose/quality check, and SFace pipeline.

Strictly processes all webcam frames in RAM (`numpy.ndarray`)—never writes images to disk.
"""

from __future__ import annotations

import base64
import binascii
import math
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


def normalize_lighting_clahe(frame: np.ndarray) -> np.ndarray:
    """Apply luminance-only CLAHE in LAB color space to normalize uneven lighting."""
    if frame is None or frame.size == 0:
        raise ValueError("Frame must be non-empty for CLAHE normalization")

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_norm = clahe.apply(l_chan)
    merged = cv2.merge((l_norm, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _assess_pose(landmarks: dict[str, list[float]]) -> tuple[float, float, bool]:
    """Compute eye-line roll (degrees) and eye-to-nose yaw asymmetry from 5 landmarks."""
    rx, ry = landmarks["right_eye"]
    lx, ly = landmarks["left_eye"]
    nx, ny = landmarks["nose"]
    mrx, mry = landmarks["mouth_right"]
    mlx, mly = landmarks["mouth_left"]

    dx = lx - rx
    dy = ly - ry
    roll_deg = abs(math.degrees(math.atan2(dy, max(abs(dx), 1e-6))))

    eye_span = max(abs(dx), 1e-6)
    d_right = abs(nx - rx)
    d_left = abs(nx - lx)
    yaw_asymmetry = abs(d_left - d_right) / eye_span

    mid_eye_y = 0.5 * (ry + ly)
    mid_mouth_y = 0.5 * (mry + mly)
    invalid_vertical_order = mid_mouth_y <= mid_eye_y or ny < mid_eye_y - eye_span * 0.15

    poor_pose = (
        roll_deg > config.MAX_ROLL_DEGREES
        or yaw_asymmetry > config.MAX_YAW_ASYMMETRY
        or invalid_vertical_order
    )
    return round(roll_deg, 2), round(yaw_asymmetry, 4), poor_pose


def _assess_face_quality(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    landmarks: dict[str, list[float]],
    det_confidence: float,
) -> dict[str, Any]:
    """Evaluate face size, Laplacian sharpness, brightness, and 5-landmark pose."""
    img_h, img_w = frame.shape[:2]
    x, y, w, h = bbox

    too_small = w < config.MIN_FACE_SIZE_PX or h < config.MIN_FACE_SIZE_PX
    roll_deg, yaw_asymmetry, poor_pose = _assess_pose(landmarks)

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
            "poor_pose": True,
            "blur_score": 0.0,
            "brightness": 0.0,
            "roll_deg": roll_deg,
            "yaw_asymmetry": yaw_asymmetry,
            "quality_score": 0.0,
            "flags": ["too_small", "too_blurry", "poor_lighting", "poor_pose"],
        }

    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    too_blurry = blur_score < config.MIN_BLUR_VARIANCE
    poor_lighting = (
        brightness < config.MIN_BRIGHTNESS
        or brightness > config.MAX_BRIGHTNESS
        or contrast_std < 12.0
    )

    flags: list[str] = []
    if too_small:
        flags.append("too_small")
    if too_blurry:
        flags.append("too_blurry")
    if poor_lighting:
        flags.append("poor_lighting")
    if poor_pose:
        flags.append("poor_pose")

    # Normalized composite quality score in [0, 1]
    size_score = min(1.0, min(w, h) / 180.0)
    blur_norm = min(1.0, blur_score / max(config.MIN_BLUR_VARIANCE * 2.2, 1.0))
    light_dist = abs(brightness - 130.0) / 130.0
    light_norm = max(0.0, 1.0 - light_dist)
    pose_norm = max(
        0.0,
        1.0
        - 0.5 * (roll_deg / max(config.MAX_ROLL_DEGREES * 1.5, 1.0))
        - 0.5 * (yaw_asymmetry / max(config.MAX_YAW_ASYMMETRY * 1.5, 0.1)),
    )
    quality_score = round(
        0.30 * det_confidence
        + 0.20 * size_score
        + 0.25 * blur_norm
        + 0.10 * light_norm
        + 0.15 * pose_norm,
        4,
    )

    return {
        "passed": len(flags) == 0,
        "too_small": too_small,
        "too_blurry": too_blurry,
        "poor_lighting": poor_lighting,
        "poor_pose": poor_pose,
        "blur_score": round(blur_score, 2),
        "brightness": round(brightness, 2),
        "contrast_std": round(contrast_std, 2),
        "roll_deg": roll_deg,
        "yaw_asymmetry": yaw_asymmetry,
        "quality_score": quality_score,
        "flags": flags,
    }


def detect_faces(frame: np.ndarray) -> list[dict[str, Any]]:
    """Detect faces with YuNet at native resolution (capped at 1280x720) in memory."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Frame must be a non-empty numpy array")

    orig_h, orig_w = frame.shape[:2]
    scale = min(
        1.0,
        config.MAX_DETECTION_WIDTH / float(orig_w),
        config.MAX_DETECTION_HEIGHT / float(orig_h),
    )

    if scale < 1.0:
        det_w = max(1, int(round(orig_w * scale)))
        det_h = max(1, int(round(orig_h * scale)))
        det_frame = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_AREA)
    else:
        det_w, det_h = orig_w, orig_h
        det_frame = frame

    detector = get_detector()

    with get_detector_lock():
        detector.setInputSize((det_w, det_h))
        detector.setScoreThreshold(float(config.DETECTION_SCORE_THRESHOLD))
        detector.setNMSThreshold(float(config.DETECTION_NMS_THRESHOLD))
        _, raw_faces = detector.detect(det_frame)

    if raw_faces is None or len(raw_faces) == 0:
        return []

    inv_scale = 1.0 / scale
    results: list[dict[str, Any]] = []
    for raw_row in raw_faces:
        face_row = raw_row.astype(np.float32).copy()
        if scale < 1.0:
            face_row[0:14] *= inv_scale

        x, y, w, h = (int(round(v)) for v in face_row[0:4])
        det_conf = float(face_row[14])

        if w < 20 or h < 20 or x + w <= 0 or y + h <= 0 or x >= orig_w or y >= orig_h:
            continue

        landmarks = {
            "right_eye": [round(float(face_row[4]), 1), round(float(face_row[5]), 1)],
            "left_eye": [round(float(face_row[6]), 1), round(float(face_row[7]), 1)],
            "nose": [round(float(face_row[8]), 1), round(float(face_row[9]), 1)],
            "mouth_right": [round(float(face_row[10]), 1), round(float(face_row[11]), 1)],
            "mouth_left": [round(float(face_row[12]), 1), round(float(face_row[13]), 1)],
        }

        eye_span = math.hypot(
            landmarks["left_eye"][0] - landmarks["right_eye"][0],
            landmarks["left_eye"][1] - landmarks["right_eye"][1],
        )
        mid_eye_y = 0.5 * (landmarks["right_eye"][1] + landmarks["left_eye"][1])
        mid_mouth_y = 0.5 * (landmarks["mouth_right"][1] + landmarks["mouth_left"][1])
        if eye_span < 5.0 or mid_mouth_y <= mid_eye_y:
            continue

        quality = _assess_face_quality(frame, (x, y, w, h), landmarks, det_conf)
        results.append(
            {
                "bbox": [x, y, w, h],
                "landmarks": landmarks,
                "confidence": round(det_conf, 4),
                "quality": quality,
                "face_row": face_row,
            }
        )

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
    """Apply luminance-only CLAHE, align face crop, and extract L2-normalized 128-D vector."""
    if frame is None or frame.size == 0:
        raise ValueError("Frame must be a non-empty numpy array")
    if face_row is None or len(face_row) < 15:
        raise ValueError("Invalid YuNet face detection row")

    normalized_frame = normalize_lighting_clahe(frame)
    recognizer = get_recognizer()
    row_f32 = np.asarray(face_row, dtype=np.float32).reshape(1, -1)

    with get_recognizer_lock():
        aligned_crop = recognizer.alignCrop(normalized_frame, row_f32[0])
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
    if not math.isfinite(similarity):
        return 0.0
    return max(-1.0, min(1.0, similarity))


def compute_l2_centroid(embeddings: list[np.ndarray]) -> Optional[np.ndarray]:
    """Compute L2-normalized centroid vector for a list of embeddings."""
    if not embeddings:
        return None
    stacked = np.stack([np.asarray(e, dtype=np.float32).reshape(-1) for e in embeddings], axis=0)
    mean_vec = np.mean(stacked, axis=0).astype(np.float32)
    norm = float(np.linalg.norm(mean_vec))
    if norm <= 0.0:
        return None
    return (mean_vec / norm).astype(np.float32)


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
