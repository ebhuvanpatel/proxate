"""Proxate Flask application entry point (Phases 1, 2 & 3)."""

from __future__ import annotations

import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash

# Ensure `backend/` is importable whether launched from `proxate/` or `proxate/backend/`
_BACKEND_DIR = str(Path(__file__).resolve().parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import config  # noqa: E402
from attendance_engine import (  # noqa: E402
    authenticate_student_face,
    clear_student_tracks,
    create_class,
    find_matching_unknown,
    link_unknown_to_student,
    process_attendance_scan,
)
from database import get_db_connection, get_initialized_tables, init_db  # noqa: E402
from face_recognition import (  # noqa: E402
    InvalidBiometricToken,
    compute_cosine_similarity,
    compute_l2_centroid,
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
from trust_engine import ensure_trust_and_streak_rows, get_student_trust_summary  # noqa: E402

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


def _json_dict() -> dict[str, Any]:
    """Safely parse a JSON request body as a dict (returns {} on invalid/non-dict payloads)."""
    payload = request.get_json(silent=True)
    return payload if isinstance(payload, dict) else {}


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

    @app.errorhandler(HTTPException)
    def handle_http_exception(exc: HTTPException):
        if request.path.startswith("/api/"):
            return jsonify({"error": exc.description or exc.name}), exc.code or 400
        return exc

    @app.errorhandler(Exception)
    def handle_unexpected_exception(exc: Exception):
        if request.path.startswith("/api/"):
            return jsonify({"error": f"Internal server error: {exc}"}), 500
        return jsonify({"error": "Internal server error"}), 500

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

        overall_ok = db_ready and encryption_ready and models_ready and len(tables) >= 14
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
                "similarity_high_confidence": config.HIGH_CONFIDENCE_THRESHOLD,
                "similarity_match_threshold": config.MATCH_THRESHOLD,
                "unknown_match_threshold": config.UNKNOWN_MATCH_THRESHOLD,
                "similarity_uncertain_min": config.SIMILARITY_UNCERTAIN_MIN,
                "liveness_threshold": config.LIVENESS_THRESHOLD,
                "max_golden_samples": config.MAX_GOLDEN_SAMPLES,
                "max_unknown_embeddings": config.MAX_UNKNOWN_EMBEDDINGS,
                "late_threshold_minutes": config.LATE_THRESHOLD_MINUTES,
                "initial_trust_score": config.INITIAL_TRUST_SCORE,
                "trust_alert_threshold": config.TRUST_ALERT_THRESHOLD,
                "streak_for_shield": config.STREAK_FOR_SHIELD,
            },
        }
        return jsonify(payload), status_code

    @app.get("/")
    def index_page():
        """Serve the Phase 4 Live Classroom Scanner page."""
        return send_from_directory(str(FRONTEND_DIR), "index.html")

    @app.get("/teacher")
    def teacher_page():
        """Serve the Phase 4 Teacher Analytics Dashboard page."""
        return send_from_directory(str(FRONTEND_DIR), "teacher.html")

    @app.get("/student")
    def student_page():
        """Serve the Phase 4 Student Face-Scan Portal page."""
        return send_from_directory(str(FRONTEND_DIR), "student.html")

    @app.get("/assets/<path:filename>")
    def frontend_assets(filename: str):
        """Serve shared frontend static assets."""
        return send_from_directory(str(FRONTEND_DIR / "assets"), filename)

    @app.get("/camera-test")
    def camera_test_page():
        """Serve the standalone webcam test page for live verification."""
        return send_from_directory(str(FRONTEND_DIR), "camera_test.html")

    @app.get("/api/students")
    def list_students():
        """List enrolled students with embedding counts, trust score, streak, and shields."""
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
                    s.contact_info,
                    s.original_unknown_id,
                    s.created_at,
                    COALESCE(ts.score, 100) AS trust_score,
                    COALESCE(ts.alert_triggered, 0) AS alert_triggered,
                    COALESCE(st.current_streak, 0) AS current_streak,
                    COALESCE(st.longest_streak, 0) AS longest_streak,
                    (
                        SELECT COUNT(*)
                        FROM consistency_shields cs
                        WHERE cs.student_id = s.student_id AND cs.status = 'AVAILABLE'
                    ) AS available_shields,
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
            students_list = []
            for row in rows:
                item = dict(row)
                item["trust_frozen"] = int(item["trust_score"]) < config.TRUST_ALERT_THRESHOLD
                students_list.append(item)
            return jsonify({"students": students_list}), 200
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
        """Enroll a student from 1-5 webcam frames, with optional/auto Time-Machine linking."""
        data = _json_dict()
        usn = str(data.get("usn", "")).strip().upper()
        name = str(data.get("name") or data.get("full_name") or "").strip()
        email = str(data.get("email") or "").strip() or None
        section = str(data.get("section") or "").strip() or None
        raw_password = str(data.get("password") or "").strip()
        password_hash = generate_password_hash(raw_password) if raw_password else None
        contact_info = (
            str(
                data.get("contact_info")
                or data.get("telegram_chat_id")
                or data.get("phone")
                or ""
            ).strip()
            or None
        )
        explicit_unknown_id = str(data.get("unknown_id") or "").strip().upper() or None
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
        raw_embeddings: list[np.ndarray] = []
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
            raw_embeddings.append(embedding)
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
            time_machine_result: dict[str, Any] | None = None

            with conn:
                conn.execute(
                    """
                    INSERT INTO students (student_id, usn, full_name, email, section, contact_info, password_hash, consent_given)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (student_id, usn, name, email, section, contact_info, password_hash, consent_given),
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
                            confidence_score,
                            quality_score
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "STUDENT",
                            student_id,
                            sqlite3.Binary(item["encrypted_embedding"]),
                            sample_type,
                            is_golden,
                            item["confidence"],
                            item["quality_score"],
                        ),
                    )

                ensure_trust_and_streak_rows(conn, student_id)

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

                # Time-Machine Retroactive Linking (explicit unknown_id or biometric match >= 0.50)
                target_unknown_id = explicit_unknown_id
                matched_similarity: float | None = None
                if target_unknown_id is None:
                    matched_pair = find_matching_unknown(conn, raw_embeddings)
                    if matched_pair is not None:
                        target_unknown_id, matched_similarity = matched_pair

                if target_unknown_id is not None:
                    try:
                        time_machine_result = link_unknown_to_student(
                            conn,
                            unknown_id=target_unknown_id,
                            student_id=student_id,
                            actor_id="api_enroll",
                        )
                        if matched_similarity is not None:
                            time_machine_result["matched_similarity"] = round(
                                matched_similarity, 4
                            )
                    except ValueError as exc:
                        if explicit_unknown_id is not None:
                            return jsonify({"error": str(exc)}), 404

                trust_summary = get_student_trust_summary(conn, student_id)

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
                            "contact_info": contact_info,
                            **trust_summary,
                        },
                        "embeddings_stored": len(extracted),
                        "golden_sample_frame_index": golden_idx,
                        "quality_warnings": quality_warnings,
                        "time_machine_linked": time_machine_result,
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

        grouped: dict[str, dict[str, Any]] = {}
        for row in rows:
            try:
                emb = decrypt_embedding(bytes(row["encrypted_embedding"]))
                sid = row["student_id"]
                if sid not in grouped:
                    grouped[sid] = {
                        "student_id": sid,
                        "usn": row["usn"],
                        "name": row["full_name"],
                        "section": row["section"],
                        "samples": [],
                    }
                grouped[sid]["samples"].append(emb)
            except (ValueError, InvalidBiometricToken):
                continue

        gallery = list(grouped.values())
        for entry in gallery:
            entry["centroid"] = compute_l2_centroid(entry["samples"])

        matches: list[dict[str, Any]] = []
        for det in detections:
            probe_emb = extract_embedding(frame, det["face_row"])

            top_match = None
            top_sim = 0.0
            for entry in gallery:
                max_s = max(compute_cosine_similarity(probe_emb, s) for s in entry["samples"])
                c_sim = (
                    compute_cosine_similarity(probe_emb, entry["centroid"])
                    if entry["centroid"] is not None
                    else max_s
                )
                sim = max(max_s, c_sim)
                if top_match is None or sim > top_sim:
                    top_match = entry
                    top_sim = float(sim)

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
                    "enrolled_embedding_count": sum(len(e["samples"]) for e in gallery),
                    "matches": matches,
                    "frame_size": {"width": img_w, "height": img_h},
                    "latency_ms": latency_ms,
                }
            ),
            200,
        )

    # ------------------------------------------------------------------
    # Phase 3 Endpoints: Classes, Unified Scan, Live Attendance, Auto-ID, Time-Machine
    # ------------------------------------------------------------------

    @app.post("/api/classes")
    def api_create_class():
        """Create a scheduled or active class session."""
        data = _json_dict()
        subject_name = str(data.get("subject_name") or data.get("subject") or "").strip()
        if not subject_name:
            return jsonify({"error": "Missing required field: 'subject_name'"}), 400

        conn = get_db_connection()
        try:
            with conn:
                created = create_class(
                    conn,
                    subject_name=subject_name,
                    class_date=data.get("class_date"),
                    start_time=data.get("start_time"),
                    end_time=data.get("end_time"),
                    late_threshold_mins=data.get("late_threshold_mins"),
                    status=str(data.get("status") or "ACTIVE"),
                )
            return jsonify({"class": created}), 201
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        finally:
            conn.close()

    @app.get("/api/classes")
    def api_list_classes():
        """List classes ordered by newest first with attendance totals."""
        conn = get_db_connection()
        try:
            rows = conn.execute(
                """
                SELECT
                    c.*,
                    COUNT(a.id) AS attendance_count
                FROM classes c
                LEFT JOIN attendance a ON a.class_id = c.id
                GROUP BY c.id
                ORDER BY c.class_date DESC, c.id DESC
                """
            ).fetchall()
            return jsonify({"classes": [dict(row) for row in rows]}), 200
        finally:
            conn.close()

    @app.post("/api/attendance/scan")
    def api_attendance_scan():
        """Unified live scan: recognition + Auto-ID + attendance + golden sample + trust/shields."""
        data = _json_dict()
        image_b64 = data.get("image")
        if not image_b64:
            return jsonify({"error": "Missing required field: 'image'"}), 400

        raw_class_id = data.get("class_id")
        class_id: int | None = None
        if raw_class_id is not None and str(raw_class_id).strip() != "":
            try:
                class_id = int(raw_class_id)
            except (TypeError, ValueError):
                return jsonify({"error": "'class_id' must be an integer"}), 400

        conn = get_db_connection()
        try:
            result = process_attendance_scan(conn, image_b64=image_b64, class_id=class_id)
            return jsonify(result), 200
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        finally:
            conn.close()

    @app.get("/api/attendance/live")
    def api_attendance_live():
        """Return today's (or specified class_id's) live attendance log for students & UNK-XXXX."""
        raw_class_id = request.args.get("class_id")
        today_str = datetime.now().strftime("%Y-%m-%d")

        conn = get_db_connection()
        try:
            params: list[Any] = []
            where_clause = "WHERE c.class_date = ?"
            params.append(today_str)

            if raw_class_id:
                try:
                    cid = int(raw_class_id)
                except ValueError:
                    return jsonify({"error": "'class_id' query param must be an integer"}), 400
                where_clause = "WHERE a.class_id = ?"
                params = [cid]

            rows = conn.execute(
                f"""
                SELECT
                    a.id AS attendance_id,
                    a.class_id,
                    c.subject_name,
                    c.class_date,
                    c.start_time,
                    a.identity_type,
                    a.identity_id,
                    a.status,
                    a.first_detected_at,
                    a.last_detected_at,
                    a.confidence,
                    a.needs_teacher_review,
                    a.shield_used,
                    a.notes,
                    CASE
                        WHEN a.identity_type = 'STUDENT' THEN s.usn
                        ELSE a.identity_id
                    END AS display_usn,
                    CASE
                        WHEN a.identity_type = 'STUDENT' THEN s.full_name
                        ELSE 'Unregistered (' || a.identity_id || ')'
                    END AS display_name,
                    s.section,
                    ts.score AS trust_score,
                    st.current_streak AS current_streak,
                    (
                        SELECT COUNT(*)
                        FROM consistency_shields cs
                        WHERE cs.student_id = a.identity_id
                          AND a.identity_type = 'STUDENT'
                          AND cs.status = 'AVAILABLE'
                    ) AS available_shields,
                    u.detection_count AS unknown_detection_count
                FROM attendance a
                JOIN classes c ON c.id = a.class_id
                LEFT JOIN students s
                    ON a.identity_type = 'STUDENT' AND s.student_id = a.identity_id
                LEFT JOIN trust_scores ts
                    ON a.identity_type = 'STUDENT' AND ts.student_id = a.identity_id
                LEFT JOIN attendance_streaks st
                    ON a.identity_type = 'STUDENT' AND st.student_id = a.identity_id
                LEFT JOIN unknown_students u
                    ON a.identity_type = 'UNKNOWN' AND u.unknown_id = a.identity_id
                {where_clause}
                ORDER BY a.last_detected_at DESC, a.id DESC
                """,
                params,
            ).fetchall()

            return (
                jsonify(
                    {
                        "date": today_str,
                        "count": len(rows),
                        "records": [dict(row) for row in rows],
                    }
                ),
                200,
            )
        finally:
            conn.close()

    @app.get("/api/unknown-students")
    def api_list_unknown_students():
        """List auto-assigned UNK-XXXX profiles (active by default)."""
        status_filter = str(request.args.get("status") or "ACTIVE").strip().upper()
        conn = get_db_connection()
        try:
            where = ""
            params: list[Any] = []
            if status_filter != "ALL":
                if status_filter not in ("ACTIVE", "MERGED"):
                    return jsonify({"error": "Invalid status filter"}), 400
                where = "WHERE u.status = ?"
                params.append(status_filter)

            rows = conn.execute(
                f"""
                SELECT
                    u.unknown_id,
                    u.first_seen,
                    u.last_seen,
                    u.detection_count,
                    u.status,
                    u.merged_to_student_id,
                    COUNT(DISTINCT a.id) AS attendance_count,
                    (
                        SELECT COUNT(*)
                        FROM unknown_face_embeddings ufe
                        WHERE ufe.unknown_id = u.unknown_id
                    ) AS embedding_count
                FROM unknown_students u
                LEFT JOIN attendance a
                    ON a.identity_type = 'UNKNOWN' AND a.identity_id = u.unknown_id
                {where}
                GROUP BY u.unknown_id
                ORDER BY u.last_seen DESC, u.unknown_id DESC
                """,
                params,
            ).fetchall()
            return jsonify({"unknown_students": [dict(row) for row in rows]}), 200
        finally:
            conn.close()

    def _resolve_student_row(conn: sqlite3.Connection, identifier: str) -> sqlite3.Row | None:
        ident = identifier.strip()
        row = conn.execute(
            """
            SELECT *
            FROM students
            WHERE student_id = ? OR UPPER(usn) = UPPER(?)
            LIMIT 1
            """,
            (ident, ident),
        ).fetchone()
        if row is None and ident.isdigit():
            num = int(ident)
            row = conn.execute(
                """
                SELECT *
                FROM students
                WHERE student_id = ? OR rowid = ?
                LIMIT 1
                """,
                (f"STU_{num:03d}", num),
            ).fetchone()
        return row

    def _build_student_profile_payload(
        conn: sqlite3.Connection,
        student_row: sqlite3.Row,
    ) -> dict[str, Any]:
        sid = student_row["student_id"]
        trust_summary = get_student_trust_summary(conn, sid)

        history_rows = conn.execute(
            """
            SELECT id, class_id, delta, previous_score, new_score, reason, created_at
            FROM trust_score_history
            WHERE student_id = ?
            ORDER BY id DESC
            LIMIT 50
            """,
            (sid,),
        ).fetchall()

        shield_rows = conn.execute(
            """
            SELECT id, earned_at, earned_from_streak, status, used_for_class_id, used_at
            FROM consistency_shields
            WHERE student_id = ?
            ORDER BY id DESC
            """,
            (sid,),
        ).fetchall()

        att_rows = conn.execute(
            """
            SELECT
                a.id AS attendance_id,
                a.class_id,
                c.subject_name,
                c.class_date,
                c.start_time,
                a.status,
                a.first_detected_at,
                a.last_detected_at,
                a.confidence,
                a.shield_used,
                a.notes
            FROM attendance a
            JOIN classes c ON c.id = a.class_id
            WHERE a.identity_type = 'STUDENT' AND a.identity_id = ?
            ORDER BY c.class_date DESC, c.start_time DESC, a.id DESC
            """,
            (sid,),
        ).fetchall()

        att_list = [dict(r) for r in att_rows]
        total_classes = len(att_list)
        present_count = sum(1 for r in att_list if r["status"] == "PRESENT")
        late_count = sum(1 for r in att_list if r["status"] == "LATE")
        absent_count = sum(1 for r in att_list if r["status"] == "ABSENT")
        excused_count = sum(1 for r in att_list if r["status"] == "EXCUSED")
        attended = present_count + late_count + excused_count
        att_pct = round((attended / total_classes) * 100.0, 1) if total_classes > 0 else 0.0

        return {
            "student_id": sid,
            "usn": student_row["usn"],
            "name": student_row["full_name"],
            "full_name": student_row["full_name"],
            "email": student_row["email"],
            "section": student_row["section"],
            "contact_info": student_row["contact_info"],
            "has_password": bool(student_row["password_hash"]) if "password_hash" in student_row.keys() else False,
            "original_unknown_id": student_row["original_unknown_id"],
            "created_at": student_row["created_at"],
            "streak_target": config.STREAK_FOR_SHIELD,
            **trust_summary,
            "trust_history": [dict(r) for r in history_rows],
            "shields": [dict(r) for r in shield_rows],
            "attendance_percentage": att_pct,
            "attendance_stats": {
                "total_classes": total_classes,
                "present_count": present_count,
                "late_count": late_count,
                "absent_count": absent_count,
                "excused_count": excused_count,
                "attendance_percentage": att_pct,
            },
            "attendance_history": att_list,
        }

    @app.post("/api/students/link-unknown")
    def api_link_unknown():
        """Manual, zero-camera, or biometric Time-Machine merge from UNK-XXXX to a student."""
        data = _json_dict()
        unknown_id = str(data.get("unknown_id") or "").strip().upper() or None
        student_id = str(data.get("student_id") or "").strip().upper() or None
        usn = str(data.get("usn") or "").strip().upper() or None
        name = str(data.get("name") or data.get("full_name") or "").strip()
        email = str(data.get("email") or "").strip() or None
        section = str(data.get("section") or "").strip() or None
        raw_password = str(data.get("password") or "").strip()
        password_hash = generate_password_hash(raw_password) if raw_password else None
        contact_info = (
            str(
                data.get("contact_info")
                or data.get("telegram_chat_id")
                or data.get("phone")
                or ""
            ).strip()
            or None
        )
        image_b64 = data.get("image")

        conn = get_db_connection()
        try:
            created_student = False
            if not student_id and usn:
                s_row = conn.execute(
                    "SELECT student_id FROM students WHERE usn = ?",
                    (usn,),
                ).fetchone()
                if s_row is not None:
                    student_id = s_row["student_id"]

            if not student_id and not (usn and name):
                return (
                    jsonify(
                        {
                            "error": (
                                "Provide 'student_id', an existing 'usn', or both 'name' and 'usn' to create and link"
                            )
                        }
                    ),
                    400,
                )

            matched_similarity: float | None = None
            if not unknown_id:
                if not image_b64:
                    return (
                        jsonify(
                            {"error": "Provide 'unknown_id' or a webcam 'image' for biometric matching"}
                        ),
                        400,
                    )
                try:
                    frame = decode_base64_frame(image_b64)
                    detections = detect_faces(frame)
                except ValueError as exc:
                    return jsonify({"error": str(exc)}), 400

                if len(detections) != 1:
                    return (
                        jsonify(
                            {
                                "error": (
                                    f"Expected 1 face in biometric Time-Machine image, got {len(detections)}"
                                )
                            }
                        ),
                        400,
                    )
                probe_emb = extract_embedding(frame, detections[0]["face_row"])
                matched_pair = find_matching_unknown(conn, [probe_emb])
                if matched_pair is None:
                    return (
                        jsonify(
                            {"error": "No active UNK-XXXX profile matched this face"}
                        ),
                        404,
                    )
                unknown_id, matched_similarity = matched_pair

            with conn:
                if not student_id:
                    student_id = _next_student_id(conn)
                    conn.execute(
                        """
                        INSERT INTO students (
                            student_id, usn, full_name, email, section, contact_info, password_hash, consent_given
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                        """,
                        (student_id, usn, name, email, section, contact_info, password_hash),
                    )
                    ensure_trust_and_streak_rows(conn, student_id)
                    conn.execute(
                        """
                        INSERT INTO audit_logs (actor_type, actor_id, action, target_type, target_id, details)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "TEACHER",
                            "api_link_unknown",
                            "ENROLL_STUDENT",
                            "students",
                            student_id,
                            f"Created student {usn} ({name}) during Time-Machine link from {unknown_id}.",
                        ),
                    )
                    created_student = True
                elif contact_info or password_hash:
                    if contact_info:
                        conn.execute(
                            """
                            UPDATE students
                            SET contact_info = COALESCE(NULLIF(contact_info, ''), ?)
                            WHERE student_id = ?
                            """,
                            (contact_info, student_id),
                        )
                    if password_hash:
                        conn.execute(
                            "UPDATE students SET password_hash = COALESCE(password_hash, ?) WHERE student_id = ?",
                            (password_hash, student_id),
                        )

                result = link_unknown_to_student(
                    conn,
                    unknown_id=unknown_id,
                    student_id=student_id,
                    actor_id="api_link_unknown",
                )
                s_row_after = _resolve_student_row(conn, student_id)
                profile = (
                    _build_student_profile_payload(conn, s_row_after)
                    if s_row_after is not None
                    else None
                )

            if matched_similarity is not None:
                result["matched_similarity"] = round(matched_similarity, 4)
            result["created_student"] = created_student
            if profile is not None:
                result["profile"] = profile

            return jsonify({"message": "Time-Machine link completed", **result}), 200
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404
        finally:
            conn.close()

    @app.get("/api/teacher/overview")
    def api_teacher_overview():
        """Return KPIs for the Teacher Analytics Dashboard."""
        today_str = datetime.now().strftime("%Y-%m-%d")
        conn = get_db_connection()
        try:
            registered_students = conn.execute(
                "SELECT COUNT(*) FROM students"
            ).fetchone()[0]
            today_present = conn.execute(
                """
                SELECT COUNT(*)
                FROM attendance a
                JOIN classes c ON c.id = a.class_id
                WHERE c.class_date = ? AND a.status = 'PRESENT'
                """,
                (today_str,),
            ).fetchone()[0]
            today_late = conn.execute(
                """
                SELECT COUNT(*)
                FROM attendance a
                JOIN classes c ON c.id = a.class_id
                WHERE c.class_date = ? AND a.status = 'LATE'
                """,
                (today_str,),
            ).fetchone()[0]
            active_unknowns = conn.execute(
                "SELECT COUNT(*) FROM unknown_students WHERE status = 'ACTIVE'"
            ).fetchone()[0]
            unread_alerts = conn.execute(
                "SELECT COUNT(*) FROM notifications WHERE is_read = 0"
            ).fetchone()[0]
            blocked_spoof_attempts = conn.execute(
                "SELECT COUNT(*) FROM audit_logs WHERE action = 'PROXY_SPOOF_BLOCKED'"
            ).fetchone()[0]

            return (
                jsonify(
                    {
                        "date": today_str,
                        "registered_students": int(registered_students),
                        "today_present": int(today_present),
                        "today_late": int(today_late),
                        "active_unknowns": int(active_unknowns),
                        "unread_alerts": int(unread_alerts),
                        "blocked_spoof_attempts": int(blocked_spoof_attempts),
                    }
                ),
                200,
            )
        finally:
            conn.close()

    @app.post("/api/student/face-login")
    def api_student_face_login():
        """Authenticate a student via webcam frame(s) in RAM."""
        data = _json_dict()
        conn = get_db_connection()
        try:
            auth_res = authenticate_student_face(
                conn,
                image_b64=data.get("image"),
                images_b64=data.get("images"),
            )
            if auth_res["status"] == "SPOOF_BLOCKED":
                return jsonify(auth_res), 403

            if auth_res["status"] == "REGISTERED":
                s_row = _resolve_student_row(conn, auth_res["student_id"])
                if s_row is None:
                    return jsonify({"error": "Matched student record not found"}), 404
                profile = _build_student_profile_payload(conn, s_row)
                return (
                    jsonify(
                        {
                            "status": "REGISTERED",
                            "similarity": auth_res["similarity"],
                            "liveness": auth_res["liveness"],
                            "profile": profile,
                            **profile,
                        }
                    ),
                    200,
                )

            return jsonify(auth_res), 200
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        finally:
            conn.close()

    @app.post("/api/student/credential-login")
    def api_student_credential_login():
        """Authenticate a student using USN (or student_id) and password."""
        data = _json_dict()
        identifier = str(
            data.get("usn") or data.get("student_id") or data.get("identifier") or ""
        ).strip()
        password = str(data.get("password") or "")

        if not identifier or not password:
            return jsonify({"error": "Both 'usn' and 'password' are required"}), 400

        conn = get_db_connection()
        try:
            s_row = _resolve_student_row(conn, identifier)
            if s_row is None:
                return jsonify({"error": "Invalid USN or password"}), 401

            stored_hash = s_row["password_hash"] if "password_hash" in s_row.keys() else None
            if not stored_hash:
                return (
                    jsonify(
                        {
                            "error": (
                                "Password not set for this account. Please sign in with Face first and set a password in your profile."
                            )
                        }
                    ),
                    401,
                )

            if not check_password_hash(stored_hash, password):
                return jsonify({"error": "Invalid USN or password"}), 401

            sid = s_row["student_id"]
            with conn:
                conn.execute(
                    """
                    INSERT INTO audit_logs (actor_type, actor_id, action, target_type, target_id, details)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "SYSTEM",
                        "api_credential_login",
                        "STUDENT_CREDENTIAL_LOGIN",
                        "students",
                        sid,
                        f"Student {s_row['usn']} ({sid}) signed in with credentials.",
                    ),
                )

            profile = _build_student_profile_payload(conn, s_row)
            return (
                jsonify(
                    {
                        "status": "REGISTERED",
                        "login_method": "CREDENTIALS",
                        "profile": profile,
                        **profile,
                    }
                ),
                200,
            )
        finally:
            conn.close()

    def _erase_student_record(student_id: str):
        """Delete a student and clean up all dependent rows with a STUDENT_ERASED audit log."""
        conn = get_db_connection()
        try:
            s_row = _resolve_student_row(conn, student_id)
            if s_row is None:
                return jsonify({"error": f"Student '{student_id}' not found"}), 404

            sid = s_row["student_id"]
            usn = s_row["usn"]
            full_name = s_row["full_name"]

            with conn:
                conn.execute(
                    "UPDATE unknown_students SET merged_to_student_id = NULL WHERE merged_to_student_id = ?",
                    (sid,),
                )
                conn.execute(
                    "DELETE FROM face_embeddings WHERE identity_type = 'STUDENT' AND identity_id = ?",
                    (sid,),
                )
                deleted_att = conn.execute(
                    "DELETE FROM attendance WHERE identity_type = 'STUDENT' AND identity_id = ?",
                    (sid,),
                ).rowcount
                conn.execute("DELETE FROM notifications WHERE student_id = ?", (sid,))
                conn.execute("DELETE FROM consistency_shields WHERE student_id = ?", (sid,))
                conn.execute("DELETE FROM attendance_streaks WHERE student_id = ?", (sid,))
                conn.execute("DELETE FROM trust_score_history WHERE student_id = ?", (sid,))
                conn.execute("DELETE FROM trust_scores WHERE student_id = ?", (sid,))
                conn.execute("DELETE FROM students WHERE student_id = ?", (sid,))
                conn.execute(
                    """
                    INSERT INTO audit_logs (actor_type, actor_id, action, target_type, target_id, details)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "TEACHER",
                        "api_erase_student",
                        "STUDENT_ERASED",
                        "students",
                        sid,
                        f"Erased student {usn} ({full_name}, {sid}) and cleaned {int(deleted_att)} attendance record(s).",
                    ),
                )

            clear_student_tracks(sid)
            return (
                jsonify(
                    {
                        "message": f"Student {usn} ({full_name}) erased",
                        "student_id": sid,
                        "usn": usn,
                        "deleted_attendance_count": int(deleted_att),
                    }
                ),
                200,
            )
        finally:
            conn.close()

    @app.delete("/api/students/<student_id>")
    def api_delete_student(student_id: str):
        """Erase a student and all dependent records."""
        return _erase_student_record(student_id)

    @app.post("/api/students/<student_id>/delete")
    def api_delete_student_post(student_id: str):
        """POST alias to erase a student and all dependent records."""
        return _erase_student_record(student_id)

    @app.get("/api/students/<student_id>/profile")
    def api_get_student_profile(student_id: str):
        """Return full student profile, trust history, streak armor, and attendance history."""
        conn = get_db_connection()
        try:
            s_row = _resolve_student_row(conn, student_id)
            if s_row is None:
                return jsonify({"error": f"Student '{student_id}' not found"}), 404
            profile = _build_student_profile_payload(conn, s_row)
            return jsonify(profile), 200
        finally:
            conn.close()

    @app.put("/api/students/<student_id>/profile")
    def api_update_student_profile(student_id: str):
        """Update editable student profile fields (name, usn, contact_info, section, email, password)."""
        data = _json_dict()
        conn = get_db_connection()
        try:
            s_row = _resolve_student_row(conn, student_id)
            if s_row is None:
                return jsonify({"error": f"Student '{student_id}' not found"}), 404

            sid = s_row["student_id"]
            new_name = (
                str(data.get("name") or data.get("full_name") or "").strip()
                if ("name" in data or "full_name" in data)
                else s_row["full_name"]
            )
            new_usn = (
                str(data.get("usn") or "").strip().upper()
                if "usn" in data
                else s_row["usn"]
            )
            new_contact = (
                str(data.get("contact_info") or "").strip() or None
                if "contact_info" in data
                else s_row["contact_info"]
            )
            new_section = (
                str(data.get("section") or "").strip() or None
                if "section" in data
                else s_row["section"]
            )
            new_email = (
                str(data.get("email") or "").strip() or None
                if "email" in data
                else s_row["email"]
            )
            raw_password = str(data.get("password") or "").strip()
            new_password_hash = (
                generate_password_hash(raw_password)
                if raw_password
                else (s_row["password_hash"] if "password_hash" in s_row.keys() else None)
            )

            if not new_name:
                return jsonify({"error": "'name' cannot be empty"}), 400
            if not new_usn:
                return jsonify({"error": "'usn' cannot be empty"}), 400

            if new_usn != s_row["usn"]:
                conflict = conn.execute(
                    "SELECT student_id FROM students WHERE usn = ? AND student_id != ?",
                    (new_usn, sid),
                ).fetchone()
                if conflict is not None:
                    return jsonify({"error": f"USN '{new_usn}' is already assigned to another student"}), 409

            with conn:
                conn.execute(
                    """
                    UPDATE students
                    SET full_name = ?, usn = ?, contact_info = ?, section = ?, email = ?, password_hash = ?
                    WHERE student_id = ?
                    """,
                    (new_name, new_usn, new_contact, new_section, new_email, new_password_hash, sid),
                )
                conn.execute(
                    """
                    INSERT INTO audit_logs (actor_type, actor_id, action, target_type, target_id, details)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "SYSTEM",
                        "api_student_profile",
                        "UPDATE_STUDENT_PROFILE",
                        "students",
                        sid,
                        f"Updated profile for {sid}: usn={new_usn}, name={new_name}.",
                    ),
                )

            updated_row = _resolve_student_row(conn, sid)
            assert updated_row is not None
            return jsonify(_build_student_profile_payload(conn, updated_row)), 200
        finally:
            conn.close()

    @app.get("/api/notifications")
    def api_list_notifications():
        """List recent trust score alerts, spoof alerts, and consistency shield notifications."""
        unread_only = str(request.args.get("unread_only") or "").strip() in ("1", "true", "yes")
        conn = get_db_connection()
        try:
            where = "WHERE n.is_read = 0" if unread_only else ""
            rows = conn.execute(
                f"""
                SELECT n.*, s.usn, s.full_name, s.contact_info
                FROM notifications n
                LEFT JOIN students s ON s.student_id = n.student_id
                {where}
                ORDER BY n.id DESC
                LIMIT 50
                """
            ).fetchall()
            items = []
            for row in rows:
                item = dict(row)
                item["is_read"] = bool(item.get("is_read", 0))
                items.append(item)
            return jsonify({"notifications": items}), 200
        finally:
            conn.close()

    @app.post("/api/notifications/<int:notif_id>/read")
    def api_mark_notification_read(notif_id: int):
        """Mark a notification as read."""
        conn = get_db_connection()
        try:
            existing = conn.execute(
                "SELECT id FROM notifications WHERE id = ?",
                (notif_id,),
            ).fetchone()
            if existing is None:
                return jsonify({"error": f"Notification {notif_id} not found"}), 404

            with conn:
                conn.execute(
                    "UPDATE notifications SET is_read = 1 WHERE id = ?",
                    (notif_id,),
                )
            row = conn.execute(
                """
                SELECT n.*, s.usn, s.full_name, s.contact_info
                FROM notifications n
                LEFT JOIN students s ON s.student_id = n.student_id
                WHERE n.id = ?
                """,
                (notif_id,),
            ).fetchone()
            item = dict(row)
            item["is_read"] = bool(item.get("is_read", 0))
            return jsonify({"notification": item}), 200
        finally:
            conn.close()

    @app.get("/api/audit-logs")
    def api_list_audit_logs():
        """Return security and system audit logs ordered newest first."""
        raw_limit = request.args.get("limit", "100")
        try:
            limit = max(1, min(500, int(raw_limit)))
        except ValueError:
            limit = 100
        action_filter = str(request.args.get("action") or "").strip().upper() or None

        conn = get_db_connection()
        try:
            if action_filter:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM audit_logs
                    WHERE action = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (action_filter, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM audit_logs
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return jsonify({"audit_logs": [dict(row) for row in rows]}), 200
        finally:
            conn.close()

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
