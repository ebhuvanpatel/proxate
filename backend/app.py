"""Proxate Flask application entry point (Phase 1)."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify
from flask_cors import CORS

# Ensure `backend/` is importable whether launched from `proxate/` or `proxate/backend/`
_BACKEND_DIR = str(Path(__file__).resolve().parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import config  # noqa: E402
from database import get_db_connection, get_initialized_tables, init_db  # noqa: E402
from face_recognition.crypto_utils import (  # noqa: E402
    InvalidBiometricToken,
    decrypt_bytes,
    encrypt_bytes,
)


def _check_encryption_ready() -> tuple[bool, str]:
    """Verify BIOMETRIC_ENCRYPTION_KEY works with stdlib authenticated encryption."""
    key = config.BIOMETRIC_ENCRYPTION_KEY
    if not key:
        return False, "BIOMETRIC_ENCRYPTION_KEY is not set"

    try:
        probe = b"proxate-health-probe"
        token = encrypt_bytes(probe, key)
        decrypted = decrypt_bytes(token, key)
        if decrypted != probe:
            return False, "Encryption round-trip verification failed"
        return True, "SHA-256 CTR + HMAC-SHA256 ready (stdlib, zero native crypto DLLs)"
    except (ValueError, TypeError, InvalidBiometricToken) as exc:
        return False, f"Invalid biometric encryption key: {exc}"


def create_app() -> Flask:
    """Create and configure the Proxate Flask application."""
    app = Flask(__name__)
    app.config.from_object(config.Config)

    CORS(app, resources={r"/api/*": {"origins": "*"}})

    # Initialize SQLite database schema and default teacher account on startup
    init_db()

    @app.get("/api/health")
    def health_check():
        encryption_ready, encryption_detail = _check_encryption_ready()

        tables: list[str] = []
        schema_version: int | None = None
        db_ready = False
        db_error: str | None = None

        try:
            tables = get_initialized_tables()
            conn = get_db_connection()
            try:
                row = conn.execute(
                    "SELECT MAX(version) AS version FROM schema_migrations"
                ).fetchone()
                schema_version = row["version"] if row else None
                db_ready = True
            finally:
                conn.close()
        except Exception as exc:  # pragma: no cover - surfaced in health payload
            db_error = str(exc)

        overall_ok = db_ready and encryption_ready and len(tables) == 13
        status_code = 200 if overall_ok else 503

        payload = {
            "status": "ok" if overall_ok else "degraded",
            "service": "proxate-backend",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "database": {
                "ready": db_ready,
                "path": str(config.DATABASE_PATH),
                "schema_version": schema_version,
                "table_count": len(tables),
                "tables": tables,
                "error": db_error,
            },
            "encryption": {
                "ready": encryption_ready,
                "algorithm": "SHA256-CTR-HMAC-SHA256",
                "detail": encryption_detail,
            },
            "thresholds": {
                "similarity_high_confidence": config.SIMILARITY_HIGH_CONFIDENCE,
                "similarity_match_threshold": config.SIMILARITY_MATCH_THRESHOLD,
                "similarity_uncertain_min": config.SIMILARITY_UNCERTAIN_MIN,
                "max_golden_samples": config.MAX_GOLDEN_SAMPLES,
                "late_threshold_minutes": config.LATE_THRESHOLD_MINUTES,
                "initial_trust_score": config.INITIAL_TRUST_SCORE,
                "trust_alert_threshold": config.TRUST_ALERT_THRESHOLD,
                "streak_for_shield": config.STREAK_FOR_SHIELD,
            },
        }
        return jsonify(payload), status_code

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
