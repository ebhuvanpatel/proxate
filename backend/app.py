"""Proxate Flask application entry point (Phases 1 & 2)."""

from __future__ import annotations

import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# Ensure `backend/` is importable whether launched from `proxate/` or `proxate/backend/`
_BACKEND_DIR = str(Path(__file__).resolve().parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import config  # noqa: E402
from database import get_db_connection, get_initialized_tables, init_db  # noqa: E402
from face_recognition import (  # noqa: E402
    InvalidBiometricToken,
    compute_cosine_similarity,
    decode_base64_frame,
    decrypt_bytes,
    decrypt_embedding,
    detect_faces,
    encrypt_bytes,
    encrypt_embedding,
    extract_embedding,
    get_models_status,
    initialize_models,
    serialize_detection,
)

FRONTEND_DIR = config.PROJECT_ROOT / "frontend"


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


def _next_student_id(conn: sqlite3.Connection) -> str:
    """Generate the next sequential STU_XXX identifier."""
    row = conn.execute(
        """
        SELECT MAX(CAST(SUBSTR(student_id, 5) AS INTEGER)) AS max_num
        FROM students
        WHERE student_id LIKE 'STU_%'
          AND GLOB('[0-9]*', SUBSTR(student_id, 5))
        """
    ).fetchone()
    next_num = (row["max_num"] or 0) + 1 if row else 1
    return f"STU_{next_num:03d}"


def _classify_similarity(similarity: float) -> tuple[str, bool, bool]:
    """Map cosine similarity to (status, matched, needs_review)."""
    if similarity >= config.SIMILARITY_HIGH_CONFIDENCE:
        return "HIGH_CONFIDENCE", True, False
    if similarity >= config.SIMILARITY_MATCH_THRESHOLD:
        return "MATCHED", True, False
    if similarity >= config.SIMILARITY_UNCERTAIN_MIN:
        return "UNCERTAIN", False, True
    return "UNKNOWN", False, False


def create_app() -> Flask:
    """Create and configure the Proxate Flask application."""
    app = Flask(__name__)
    app.config.from_object(config.Config)
    app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB for multi-frame enroll

    CORS(app, resources={r"/api/*": {"origins": "*"}})

    # Initialize SQLite schema, migrations, and default teacher account
    init_db()

    # Auto-download (if missing) and load YuNet + SFace ONNX singletons on startup
    initialize_models()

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

        models_status = get_models_status()
        models_ready = bool(
            models_status["yunet"]["loaded"] and models_status["sface"]["loaded"]
        )

        overall_ok = db_ready and encryption_ready and models_ready and len(tables) == 13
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
            "models": models_status,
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

    @app.get("/camera-test")
    def camera_test_page():
        """Serve the standalone webcam test page for live Phase 2 verification."""
        return send_from_directory(str(FRONTEND_DIR), "camera_test.html")

    @app.get("/api/students")
    def list_students():
        """List enrolled students with embedding counts and current trust/streak state."""
        conn = get_db_connection()
        try:
            rows = conn.execute(
                """
                SELECT
                    s.student_id,
                    s.usn,
                    s.full_name,
                    s.email,
                    s.section,
                    s.created_at,
                    COALESCE(ts.score, 100) AS trust_score,
                    COALESCE(st.current_streak, 0) AS current_streak,
                    COUNT(fe.id) AS embedding_count
                FROM students s
                LEFT JOIN trust_scores ts ON ts.student_id = s.student_id
                LEFT JOIN attendance_streaks st ON st.student_id = s.student_id
                LEFT JOIN face_embeddings fe
                    ON fe.identity_type = 'STUDENT' AND fe.identity_id = s.student_id
                GROUP BY s.student_id
                ORDER BY s.created_at DESC, s.student_id DESC
                """
            ).fetchall()
            return jsonify({"students": [dict(row) for row in rows]}), 200
        finally:
            conn.close()

    @app.post("/api/face/detect")
    def face_detect():
        """Detect faces and evaluate quality strictly in memory."""
        data = request.get_json(silent=True) or {}
        image_b64 = data.get("image")
        if not image_b64:
            return jsonify({"error": "Missing required field: 'image'"}), 400

        t0 = time.perf_counter()
        try:
            frame = decode_base64_frame(image_b64)
            detections = detect_faces(frame)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        img_h, img_w = frame.shape[:2]
        serialized = [serialize_detection(det) for det in detections]
        aggregated_flags = sorted(
            {flag for det in serialized for flag in det["quality"]["flags"]}
        )

        return (
            jsonify(
                {
                    "face_count": len(serialized),
                    "faces": serialized,
                    "quality_flags": aggregated_flags,
                    "frame_size": {"width": img_w, "height": img_h},
                    "latency_ms": latency_ms,
                }
            ),
            200,
        )

    @app.post("/api/students/enroll")
    def enroll_student():
        """Enroll a student from 1-5 webcam frames with encrypted embeddings."""
        data = request.get_json(silent=True) or {}
        usn = str(data.get("usn", "")).strip().upper()
        name = str(data.get("name") or data.get("full_name") or "").strip()
        email = str(data.get("email") or "").strip() or None
        section = str(data.get("section") or "").strip() or None
        images = data.get("images")

        if not usn:
            return jsonify({"error": "Missing required field: 'usn'"}), 400
        if not name:
            return jsonify({"error": "Missing required field: 'name'"}), 400
        if not isinstance(images, list) or not (1 <= len(images) <= 5):
            return (
                jsonify({"error": "'images' must be a list of 1 to 5 base64 frames"}),
                400,
            )

        extracted: list[dict[str, Any]] = []
        quality_warnings: list[dict[str, Any]] = []

        for idx, image_b64 in enumerate(images):
            try:
                frame = decode_base64_frame(image_b64)
                detections = detect_faces(frame)
            except ValueError as exc:
                return jsonify({"error": f"Frame {idx + 1}: {exc}"}), 400

            if len(detections) == 0:
                return (
                    jsonify({"error": f"Frame {idx + 1}: No face detected in frame"}),
                    400,
                )
            if len(detections) > 1:
                return (
                    jsonify(
                        {
                            "error": (
                                f"Frame {idx + 1}: Multiple faces ({len(detections)}) detected. "
                                "Please ensure only the student being enrolled is visible."
                            )
                        }
                    ),
                    400,
                )

            det = detections[0]
            if not det["quality"]["passed"]:
                quality_warnings.append(
                    {
                        "frame_index": idx,
                        "flags": det["quality"]["flags"],
                        "blur_score": det["quality"]["blur_score"],
                        "brightness": det["quality"]["brightness"],
                    }
                )

            embedding = extract_embedding(frame, det["face_row"])
            encrypted_blob = encrypt_embedding(embedding)
            extracted.append(
                {
                    "frame_index": idx,
                    "encrypted_embedding": encrypted_blob,
                    "confidence": float(det["confidence"]),
                    "quality_score": float(det["quality"]["quality_score"]),
                }
            )

        # Highest-quality frame becomes the initial golden sample
        golden_idx = max(
            range(len(extracted)),
            key=lambda i: extracted[i]["quality_score"],
        )

        conn = get_db_connection()
        try:
            existing = conn.execute(
                "SELECT student_id FROM students WHERE usn = ?",
                (usn,),
            ).fetchone()
            if existing is not None:
                return (
                    jsonify({"error": f"Student with USN '{usn}' is already enrolled"}),
                    409,
                )

            student_id = _next_student_id(conn)
            consent_given = 1 if data.get("consent_given", True) else 0

            with conn:
                conn.execute(
                    """
                    INSERT INTO students (student_id, usn, full_name, email, section, consent_given)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (student_id, usn, name, email, section, consent_given),
                )

                for i, item in enumerate(extracted):
                    is_golden = 1 if i == golden_idx else 0
                    sample_type = "GOLDEN" if is_golden else "INITIAL"
                    conn.execute(
                        """
                        INSERT INTO face_embeddings (
                            identity_type,
                            identity_id,
                            encrypted_embedding,
                            sample_type,
                            is_golden_sample,
                            confidence_score
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "STUDENT",
                            student_id,
                            sqlite3.Binary(item["encrypted_embedding"]),
                            sample_type,
                            is_golden,
                            item["confidence"],
                        ),
                    )

                conn.execute(
                    """
                    INSERT INTO trust_scores (student_id, score, alert_triggered)
                    VALUES (?, ?, ?)
                    """,
                    (student_id, config.INITIAL_TRUST_SCORE, 0),
                )
                conn.execute(
                    """
                    INSERT INTO attendance_streaks (student_id, current_streak, longest_streak)
                    VALUES (?, ?, ?)
                    """,
                    (student_id, 0, 0),
                )
                conn.execute(
                    """
                    INSERT INTO audit_logs (actor_type, actor_id, action, target_type, target_id, details)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "TEACHER",
                        "api_enroll",
                        "ENROLL_STUDENT",
                        "students",
                        student_id,
                        f"Enrolled {usn} ({name}) with {len(extracted)} encrypted face embeddings.",
                    ),
                )

            return (
                jsonify(
                    {
                        "message": "Student enrolled successfully",
                        "student": {
                            "student_id": student_id,
                            "usn": usn,
                            "name": name,
                            "email": email,
                            "section": section,
                            "trust_score": config.INITIAL_TRUST_SCORE,
                            "current_streak": 0,
                        },
                        "embeddings_stored": len(extracted),
                        "golden_sample_frame_index": golden_idx,
                        "quality_warnings": quality_warnings,
                    }
                ),
                201,
            )
        finally:
            conn.close()

    @app.post("/api/face/recognize-preview")
    def recognize_preview():
        """Detect faces in a frame and match against encrypted student embeddings."""
        data = request.get_json(silent=True) or {}
        image_b64 = data.get("image")
        if not image_b64:
            return jsonify({"error": "Missing required field: 'image'"}), 400

        t0 = time.perf_counter()
        try:
            frame = decode_base64_frame(image_b64)
            detections = detect_faces(frame)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        img_h, img_w = frame.shape[:2]

        # Load and decrypt enrolled student embeddings into memory for comparison
        conn = get_db_connection()
        try:
            rows = conn.execute(
                """
                SELECT
                    fe.identity_id AS student_id,
                    fe.encrypted_embedding,
                    s.usn,
                    s.full_name,
                    s.section
                FROM face_embeddings fe
                JOIN students s
                    ON fe.identity_type = 'STUDENT' AND fe.identity_id = s.student_id
                """
            ).fetchall()
        finally:
            conn.close()

        gallery: list[dict[str, Any]] = []
        for row in rows:
            try:
                emb = decrypt_embedding(bytes(row["encrypted_embedding"]))
                gallery.append(
                    {
                        "student_id": row["student_id"],
                        "usn": row["usn"],
                        "name": row["full_name"],
                        "section": row["section"],
                        "embedding": emb,
                    }
                )
            except (ValueError, InvalidBiometricToken):
                continue

        matches: list[dict[str, Any]] = []
        for det in detections:
            probe_emb = extract_embedding(frame, det["face_row"])

            # Best similarity per student_id across all their stored embeddings
            best_by_student: dict[str, dict[str, Any]] = {}
            for entry in gallery:
                sim = compute_cosine_similarity(probe_emb, entry["embedding"])
                sid = entry["student_id"]
                if sid not in best_by_student or sim > best_by_student[sid]["similarity"]:
                    best_by_student[sid] = {
                        "student_id": sid,
                        "usn": entry["usn"],
                        "name": entry["name"],
                        "section": entry["section"],
                        "similarity": sim,
                    }

            if best_by_student:
                top_match = max(
                    best_by_student.values(),
                    key=lambda item: item["similarity"],
                )
                top_sim = float(top_match["similarity"])
            else:
                top_match = None
                top_sim = 0.0

            match_status, is_matched, needs_review = _classify_similarity(top_sim)

            if match_status == "UNKNOWN" or top_match is None:
                result_identity = {
                    "student_id": None,
                    "usn": None,
                    "name": "Unknown",
                    "section": None,
                }
            else:
                result_identity = {
                    "student_id": top_match["student_id"],
                    "usn": top_match["usn"],
                    "name": top_match["name"],
                    "section": top_match["section"],
                }

            matches.append(
                {
                    "bbox": det["bbox"],
                    "landmarks": det["landmarks"],
                    "detection_confidence": det["confidence"],
                    "quality": det["quality"],
                    "matched": is_matched,
                    "match_status": match_status,
                    "needs_review": needs_review,
                    "confidence": round(max(0.0, top_sim), 4),
                    **result_identity,
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return (
            jsonify(
                {
                    "face_count": len(matches),
                    "enrolled_embedding_count": len(gallery),
                    "matches": matches,
                    "frame_size": {"width": img_w, "height": img_h},
                    "latency_ms": latency_ms,
                }
            ),
            200,
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
