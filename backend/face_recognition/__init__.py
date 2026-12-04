"""Face recognition and biometric encryption utilities for Proxate."""

from .crypto_utils import InvalidBiometricToken, decrypt_bytes, encrypt_bytes, validate_key
from .models import (
    ensure_models_downloaded,
    get_detector,
    get_models_status,
    get_recognizer,
    initialize_models,
)
from .liveness import evaluate_liveness, extract_motion_sample
from .pipeline import (
    compute_cosine_similarity,
    compute_l2_centroid,
    decode_base64_frame,
    decrypt_embedding,
    detect_faces,
    encrypt_embedding,
    extract_embedding,
    normalize_lighting_clahe,
    serialize_detection,
)

__all__ = [
    "InvalidBiometricToken",
    "compute_cosine_similarity",
    "compute_l2_centroid",
    "decode_base64_frame",
    "decrypt_bytes",
    "decrypt_embedding",
    "detect_faces",
    "encrypt_bytes",
    "encrypt_embedding",
    "ensure_models_downloaded",
    "evaluate_liveness",
    "extract_embedding",
    "extract_motion_sample",
    "get_detector",
    "get_models_status",
    "get_recognizer",
    "initialize_models",
    "normalize_lighting_clahe",
    "serialize_detection",
    "validate_key",
]
