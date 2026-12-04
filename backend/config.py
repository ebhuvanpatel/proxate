"""Central configuration module for the Proxate backend.

Loads environment variables from the project root `.env` file and defines all
biometric matching, attendance, trust score, and streak constants.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_PATH)

# Security & external service credentials
SECRET_KEY: str = os.getenv("SECRET_KEY", "")
BIOMETRIC_ENCRYPTION_KEY: str = os.getenv("BIOMETRIC_ENCRYPTION_KEY", "")
TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")

# Database & backup paths
DATABASE_DIR = BACKEND_DIR / "database"
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(DATABASE_DIR / "proxate.db")))
SCHEMA_PATH = DATABASE_DIR / "schema.sql"
BACKUP_DIR = Path(os.getenv("BACKUP_DIR", str(DATABASE_DIR / "backups")))
WEIGHTS_DIR = BACKEND_DIR / "face_recognition" / "weights"

# Biometric similarity thresholds (cosine similarity in [0, 1])
SIMILARITY_HIGH_CONFIDENCE: float = 0.65  # Golden Sample Auto-Update threshold
SIMILARITY_MATCH_THRESHOLD: float = 0.50  # Confirmed match threshold
SIMILARITY_UNCERTAIN_MIN: float = 0.40    # Manual teacher review flag threshold
MAX_GOLDEN_SAMPLES: int = 5

# Face detection & quality thresholds
DETECTION_SCORE_THRESHOLD: float = 0.60
MIN_FACE_SIZE_PX: int = 80
MIN_BLUR_VARIANCE: float = 45.0
MIN_BRIGHTNESS: float = 45.0
MAX_BRIGHTNESS: float = 225.0

# Attendance & behavioral rules
LATE_THRESHOLD_MINUTES: int = 10
INITIAL_TRUST_SCORE: int = 100
TRUST_ALERT_THRESHOLD: int = 60
STREAK_FOR_SHIELD: int = 10

# Schema migration version
SCHEMA_VERSION: int = 2

# Default seeded teacher account
DEFAULT_ADMIN_USERNAME: str = os.getenv("DEFAULT_ADMIN_USERNAME", "admin")
DEFAULT_ADMIN_PASSWORD: str = os.getenv("DEFAULT_ADMIN_PASSWORD", "admin123")


class Config:
    """Flask-compatible configuration object."""

    SECRET_KEY = SECRET_KEY
    BIOMETRIC_ENCRYPTION_KEY = BIOMETRIC_ENCRYPTION_KEY
    TELEGRAM_BOT_TOKEN = TELEGRAM_BOT_TOKEN

    DATABASE_PATH = str(DATABASE_PATH)
    SCHEMA_PATH = str(SCHEMA_PATH)
    BACKUP_DIR = str(BACKUP_DIR)
    WEIGHTS_DIR = str(WEIGHTS_DIR)

    SIMILARITY_HIGH_CONFIDENCE = SIMILARITY_HIGH_CONFIDENCE
    SIMILARITY_MATCH_THRESHOLD = SIMILARITY_MATCH_THRESHOLD
    SIMILARITY_UNCERTAIN_MIN = SIMILARITY_UNCERTAIN_MIN
    MAX_GOLDEN_SAMPLES = MAX_GOLDEN_SAMPLES

    DETECTION_SCORE_THRESHOLD = DETECTION_SCORE_THRESHOLD
    MIN_FACE_SIZE_PX = MIN_FACE_SIZE_PX
    MIN_BLUR_VARIANCE = MIN_BLUR_VARIANCE
    MIN_BRIGHTNESS = MIN_BRIGHTNESS
    MAX_BRIGHTNESS = MAX_BRIGHTNESS

    LATE_THRESHOLD_MINUTES = LATE_THRESHOLD_MINUTES
    INITIAL_TRUST_SCORE = INITIAL_TRUST_SCORE
    TRUST_ALERT_THRESHOLD = TRUST_ALERT_THRESHOLD
    STREAK_FOR_SHIELD = STREAK_FOR_SHIELD
    SCHEMA_VERSION = SCHEMA_VERSION
