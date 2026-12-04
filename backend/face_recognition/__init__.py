"""Face recognition and biometric encryption utilities for Proxate."""

from .crypto_utils import InvalidBiometricToken, decrypt_bytes, encrypt_bytes, validate_key
from .models import (
    ensure_models_downloaded,
    get_detector,
    get_models_status,
    get_recognizer,
    initialize_models,
)
from .pipeline import (
    compute_cosine_similarity,
    decode_base64_frame,
    decrypt_embedding,
    detect_faces,
    encrypt_embedding,
    extract_embedding,
    serialize_detection,
)

__all__ = [
    "InvalidBiometricToken",
    "compute_cosine_similarity",
    "decode_base64_frame",
    "decrypt_bytes",
    "decrypt_embedding",
    "detect_faces",
    "encrypt_bytes",
    "encrypt_embedding",
    "ensure_models_downloaded",
    "extract_embedding",
    "get_detector",
    "get_models_status",
    "get_recognizer",
    "initialize_models",
    "serialize_detection",
    "validate_key",
]
