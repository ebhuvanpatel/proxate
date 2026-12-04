"""OpenCV Zoo YuNet & SFace ONNX model auto-downloader and thread-safe singletons."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

import cv2
import requests

try:
    import config
except ImportError:
    from backend import config

logger = logging.getLogger(__name__)

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"

MODEL_SPECS: dict[str, dict[str, object]] = {
    "yunet": {
        "filename": YUNET_FILENAME,
        "url": (
            "https://github.com/opencv/opencv_zoo/raw/main/"
            "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        "min_bytes": 150_000,
    },
    "sface": {
        "filename": SFACE_FILENAME,
        "url": (
            "https://github.com/opencv/opencv_zoo/raw/main/"
            "models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
        ),
        "min_bytes": 20_000_000,
    },
}

_init_lock = threading.Lock()
_detector_lock = threading.Lock()
_recognizer_lock = threading.Lock()

_detector_instance: Optional[cv2.FaceDetectorYN] = None
_recognizer_instance: Optional[cv2.FaceRecognizerSF] = None


def _weights_dir() -> Path:
    weights_dir = Path(config.WEIGHTS_DIR)
    weights_dir.mkdir(parents=True, exist_ok=True)
    return weights_dir


def _download_model(url: str, destination: Path, min_bytes: int) -> Path:
    """Stream-download an ONNX model atomically via a temporary file."""
    tmp_path = destination.with_suffix(".onnx.tmp")
    logger.info("Downloading %s from %s ...", destination.name, url)

    try:
        with requests.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)

        size = tmp_path.stat().st_size
        if size < min_bytes:
            raise RuntimeError(
                f"Downloaded {destination.name} is unexpectedly small ({size} bytes < {min_bytes})"
            )

        tmp_path.replace(destination)
        logger.info("Saved %s (%d bytes)", destination.name, size)
        return destination
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def ensure_models_downloaded() -> dict[str, Path]:
    """Ensure YuNet and SFace ONNX weights exist locally, downloading if missing."""
    weights_dir = _weights_dir()
    resolved: dict[str, Path] = {}

    for key, spec in MODEL_SPECS.items():
        filename = str(spec["filename"])
        url = str(spec["url"])
        min_bytes = int(spec["min_bytes"])  # type: ignore[arg-type]
        model_path = weights_dir / filename

        if not model_path.exists() or model_path.stat().st_size < min_bytes:
            _download_model(url, model_path, min_bytes)

        resolved[key] = model_path

    return resolved


def get_detector() -> cv2.FaceDetectorYN:
    """Return the singleton `cv2.FaceDetectorYN` instance."""
    global _detector_instance
    if _detector_instance is not None:
        return _detector_instance

    with _init_lock:
        if _detector_instance is None:
            paths = ensure_models_downloaded()
            _detector_instance = cv2.FaceDetectorYN.create(
                model=str(paths["yunet"]),
                config="",
                input_size=(320, 320),
                score_threshold=float(config.DETECTION_SCORE_THRESHOLD),
                nms_threshold=float(config.DETECTION_NMS_THRESHOLD),
                top_k=5000,
            )
    return _detector_instance


def get_recognizer() -> cv2.FaceRecognizerSF:
    """Return the singleton `cv2.FaceRecognizerSF` instance."""
    global _recognizer_instance
    if _recognizer_instance is not None:
        return _recognizer_instance

    with _init_lock:
        if _recognizer_instance is None:
            paths = ensure_models_downloaded()
            _recognizer_instance = cv2.FaceRecognizerSF.create(
                model=str(paths["sface"]),
                config="",
            )
    return _recognizer_instance


def initialize_models() -> dict[str, object]:
    """Download (if needed) and warm up both YuNet and SFace singletons."""
    detector = get_detector()
    recognizer = get_recognizer()
    return {
        "yunet_loaded": detector is not None,
        "sface_loaded": recognizer is not None,
        "weights_dir": str(_weights_dir()),
        "yunet_path": str(_weights_dir() / YUNET_FILENAME),
        "sface_path": str(_weights_dir() / SFACE_FILENAME),
    }


def get_detector_lock() -> threading.Lock:
    """Lock protecting mutable `FaceDetectorYN.setInputSize` + `detect`."""
    return _detector_lock


def get_recognizer_lock() -> threading.Lock:
    """Lock protecting `FaceRecognizerSF` inference calls."""
    return _recognizer_lock


def get_models_status() -> dict[str, object]:
    """Report local model weight availability and singleton initialization state."""
    weights_dir = _weights_dir()
    yunet_path = weights_dir / YUNET_FILENAME
    sface_path = weights_dir / SFACE_FILENAME
    return {
        "weights_dir": str(weights_dir),
        "yunet": {
            "exists": yunet_path.exists(),
            "size_bytes": yunet_path.stat().st_size if yunet_path.exists() else 0,
            "loaded": _detector_instance is not None,
        },
        "sface": {
            "exists": sface_path.exists(),
            "size_bytes": sface_path.stat().st_size if sface_path.exists() else 0,
            "loaded": _recognizer_instance is not None,
        },
    }
