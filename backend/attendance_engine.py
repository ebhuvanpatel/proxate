"""Unified automatic recognition, Auto-ID, anti-spoofing, and Time-Machine engine."""

from __future__ import annotations

import sqlite3
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np

try:
    import config
except ImportError:
    from backend import config

from face_recognition import (
    InvalidBiometricToken,
    compute_cosine_similarity,
    compute_l2_centroid,
    decode_base64_frame,
    decrypt_embedding,
    detect_faces,
    encrypt_embedding,
    evaluate_liveness,
    extract_embedding,
    extract_motion_sample,
)
from trust_engine import (
    create_trust_freeze_notification_if_needed,
    ensure_trust_and_streak_rows,
    get_student_trust_summary,
    record_late_or_absent_attendance,
    record_on_time_attendance,
    record_spoof_proxy_attempt,
)

# Short-term in-memory spatial tracker for single-ID lock & 5-frame silent confirmation
_track_lock = threading.Lock()
_spatial_tracks: list[dict[str, Any]] = []


UNRECOGNIZED_PROMPT = "Face not recognized yet — look at the camera until recognized"


def reset_tracking_state() -> None:
    """Clear in-memory spatial tracking buffers (useful between isolated tests)."""
    with _track_lock:
        _spatial_tracks.clear()


def clear_student_tracks(student_id: str) -> None:
    """Clear any spatial track locks referencing a deleted student."""
    with _track_lock:
        for track in _spatial_tracks:
            if track.get("identity_type") == "STUDENT" and track.get("identity_id") == student_id:
                track["identity_type"] = None
                track["identity_id"] = None
                track["identity_meta"] = None
                track["identity_locked_at"] = 0.0


def _bbox_iou(box_a: list[int], box_b: list[int]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0
    union = float(max(aw * ah, 1) + max(bw * bh, 1) - inter)
    return inter / max(union, 1.0)


def _acquire_or_create_track(
    bbox: list[int],
    motion_sample: dict[str, float],
    now_mono: float,
    exclude_track_ids: Optional[set[int]] = None,
) -> dict[str, Any]:
    """Match a face bbox (`IoU >= 0.35`) to a short-term spatial track or create one."""
    stale_cutoff = max(config.NEW_ID_CONFIRMATION_WINDOW_SECS, config.SPATIAL_TRACK_LOCK_SECS) + 3.0
    with _track_lock:
        _spatial_tracks[:] = [
            t for t in _spatial_tracks if (now_mono - t["last_seen"]) <= stale_cutoff
        ]

        best_track: Optional[dict[str, Any]] = None
        best_iou = 0.0
        for track in _spatial_tracks:
            if exclude_track_ids and id(track) in exclude_track_ids:
                continue
            iou = _bbox_iou(bbox, track["bbox"])
            if iou >= config.SPATIAL_TRACK_IOU_THRESHOLD and iou > best_iou:
                best_iou = iou
                best_track = track

        if best_track is None:
            best_track = {
                "bbox": list(bbox),
                "last_seen": now_mono,
                "motion_history": [],
                "identity_type": None,
                "identity_id": None,
                "identity_meta": None,
                "identity_locked_at": 0.0,
                "pending_clear_samples": [],
            }
            _spatial_tracks.append(best_track)
        else:
            best_track["bbox"] = list(bbox)
            best_track["last_seen"] = now_mono

        best_track["motion_history"].append(motion_sample)
        if len(best_track["motion_history"]) > 12:
            best_track["motion_history"] = best_track["motion_history"][-12:]

        return best_track


def _now_dt() -> datetime:
    return datetime.now()


def _now_str(dt: Optional[datetime] = None) -> str:
    return (dt or _now_dt()).strftime("%Y-%m-%d %H:%M:%S")


def _today_str(dt: Optional[datetime] = None) -> str:
    return (dt or _now_dt()).strftime("%Y-%m-%d")


def _next_unknown_id(conn: sqlite3.Connection) -> str:
    """Generate sequential temporary IDs formatted as `UNK-0001`, `UNK-0002`, ..."""
    row = conn.execute(
        """
        SELECT MAX(CAST(SUBSTR(unknown_id, 5) AS INTEGER)) AS max_num
        FROM unknown_students
        WHERE unknown_id LIKE 'UNK-%'
          AND GLOB('[0-9]*', SUBSTR(unknown_id, 5))
        """
    ).fetchone()
    next_num = (row["max_num"] or 0) + 1 if row else 1
    return f"UNK-{next_num:04d}"


def _parse_class_start(class_date: str, start_time: str) -> datetime:
    """Parse `(class_date, start_time)` into a naive local `datetime`."""
    raw = f"{class_date.strip()} {start_time.strip()}"
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(start_time.strip())
    except ValueError:
        return _now_dt()


def _determine_attendance_status(
    class_row: sqlite3.Row,
    now_dt: Optional[datetime] = None,
) -> str:
    """Classify attendance as `PRESENT` or `LATE` against class start + threshold."""
    current = now_dt or _now_dt()
    start_dt = _parse_class_start(class_row["class_date"], class_row["start_time"])
    threshold = int(class_row["late_threshold_mins"])
    if current > start_dt + timedelta(minutes=threshold):
        return "LATE"
    return "PRESENT"


def create_class(
    conn: sqlite3.Connection,
    subject_name: str,
    class_date: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    late_threshold_mins: Optional[int] = None,
    status: str = "ACTIVE",
) -> dict[str, Any]:
    """Create a class session record and return it as a dict."""
    now = _now_dt()
    c_date = (class_date or _today_str(now)).strip()
    s_time = (start_time or now.strftime("%H:%M:%S")).strip()
    threshold = (
        int(late_threshold_mins)
        if late_threshold_mins is not None
        else int(config.LATE_THRESHOLD_MINUTES)
    )
    norm_status = status.strip().upper()
    if norm_status not in ("ACTIVE", "COMPLETED"):
        raise ValueError("Class status must be 'ACTIVE' or 'COMPLETED'")

    cur = conn.execute(
        """
        INSERT INTO classes
            (subject_name, class_date, start_time, end_time, late_threshold_mins, status, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (subject_name.strip(), c_date, s_time, end_time, threshold, norm_status, _now_str(now)),
    )
    row = conn.execute("SELECT * FROM classes WHERE id = ?", (cur.lastrowid,)).fetchone()
    return dict(row)


def resolve_active_class(
    conn: sqlite3.Connection,
    class_id: Optional[int] = None,
) -> sqlite3.Row:
    """Return the requested class or today's active class (auto-creating one if none exists)."""
    if class_id is not None:
        row = conn.execute("SELECT * FROM classes WHERE id = ?", (int(class_id),)).fetchone()
        if row is None:
            raise ValueError(f"Class with id={class_id} not found")
        return row

    today = _today_str()
    row = conn.execute(
        """
        SELECT *
        FROM classes
        WHERE class_date = ? AND status = 'ACTIVE'
        ORDER BY id DESC
        LIMIT 1
        """,
        (today,),
    ).fetchone()
    if row is not None:
        return row

    created = create_class(conn, subject_name="Live Session", class_date=today)
    return conn.execute("SELECT * FROM classes WHERE id = ?", (created["id"],)).fetchone()


def _maybe_update_golden_sample(
    conn: sqlite3.Connection,
    student_id: str,
    probe_emb: np.ndarray,
    det_confidence: float,
    quality_score: float,
    similarity: float,
    is_new_mark: bool,
) -> bool:
    """Auto-update golden samples when live face is high-confidence, clear, and well-posed."""
    if similarity < config.HIGH_CONFIDENCE_THRESHOLD:
        return False

    existing_rows = conn.execute(
        """
        SELECT id, quality_score, confidence_score, is_golden_sample
        FROM face_embeddings
        WHERE identity_type = 'STUDENT' AND identity_id = ?
        ORDER BY quality_score DESC, id ASC
        """,
        (student_id,),
    ).fetchall()

    max_existing_quality = max(
        (float(r["quality_score"] or 0.0) for r in existing_rows),
        default=0.0,
    )
    count = len(existing_rows)

    updated = False
    if count < config.MAX_GOLDEN_SAMPLES and (
        is_new_mark or quality_score > max_existing_quality + 0.02
    ):
        enc_blob = encrypt_embedding(probe_emb)
        conn.execute(
            """
            INSERT INTO face_embeddings (
                identity_type, identity_id, encrypted_embedding,
                sample_type, is_golden_sample, confidence_score, quality_score, created_at
            )
            VALUES ('STUDENT', ?, ?, 'INITIAL', 0, ?, ?, ?)
            """,
            (student_id, sqlite3.Binary(enc_blob), det_confidence, quality_score, _now_str()),
        )
        updated = True
    elif count >= config.MAX_GOLDEN_SAMPLES and quality_score > max_existing_quality + 0.02:
        lowest_row = existing_rows[-1]
        enc_blob = encrypt_embedding(probe_emb)
        conn.execute(
            """
            UPDATE face_embeddings
            SET encrypted_embedding = ?, confidence_score = ?, quality_score = ?, created_at = ?
            WHERE id = ?
            """,
            (
                sqlite3.Binary(enc_blob),
                det_confidence,
                quality_score,
                _now_str(),
                lowest_row["id"],
            ),
        )
        updated = True

    if updated:
        best_row = conn.execute(
            """
            SELECT id
            FROM face_embeddings
            WHERE identity_type = 'STUDENT' AND identity_id = ?
            ORDER BY quality_score DESC, confidence_score DESC, id DESC
            LIMIT 1
            """,
            (student_id,),
        ).fetchone()
        if best_row is not None:
            conn.execute(
                """
                UPDATE face_embeddings
                SET is_golden_sample = CASE WHEN id = ? THEN 1 ELSE 0 END,
                    sample_type = CASE WHEN id = ? THEN 'GOLDEN' ELSE 'INITIAL' END
                WHERE identity_type = 'STUDENT' AND identity_id = ?
                """,
                (best_row["id"], best_row["id"], student_id),
            )

    return updated


def _load_galleries(
    conn: sqlite3.Connection,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and decrypt registered student & active unknown galleries with centroids."""
    student_rows = conn.execute(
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

    grouped_students: dict[str, dict[str, Any]] = {}
    for row in student_rows:
        try:
            emb = decrypt_embedding(bytes(row["encrypted_embedding"]))
        except (ValueError, InvalidBiometricToken):
            continue
        sid = row["student_id"]
        if sid not in grouped_students:
            grouped_students[sid] = {
                "student_id": sid,
                "usn": row["usn"],
                "name": row["full_name"],
                "section": row["section"],
                "samples": [],
            }
        grouped_students[sid]["samples"].append(emb)

    student_gallery: list[dict[str, Any]] = []
    for entry in grouped_students.values():
        entry["centroid"] = compute_l2_centroid(entry["samples"])
        student_gallery.append(entry)

    # Active unknown profiles: primary store is `unknown_face_embeddings`
    unk_rows = conn.execute(
        """
        SELECT
            ufe.unknown_id,
            ufe.encrypted_embedding
        FROM unknown_face_embeddings ufe
        JOIN unknown_students u ON u.unknown_id = ufe.unknown_id
        WHERE u.status = 'ACTIVE'
        ORDER BY ufe.quality_score DESC, ufe.id ASC
        """
    ).fetchall()

    grouped_unknowns: dict[str, dict[str, Any]] = {}
    for row in unk_rows:
        try:
            emb = decrypt_embedding(bytes(row["encrypted_embedding"]))
        except (ValueError, InvalidBiometricToken):
            continue
        uid = row["unknown_id"]
        if uid not in grouped_unknowns:
            grouped_unknowns[uid] = {"unknown_id": uid, "samples": []}
        grouped_unknowns[uid]["samples"].append(emb)

    # Backward-compatible fallback for any ACTIVE unknown not yet in unknown_face_embeddings
    legacy_rows = conn.execute(
        """
        SELECT
            u.unknown_id,
            COALESCE(fe.encrypted_embedding, u.encrypted_embedding) AS enc_blob
        FROM unknown_students u
        LEFT JOIN face_embeddings fe
            ON fe.identity_type = 'UNKNOWN' AND fe.identity_id = u.unknown_id
        WHERE u.status = 'ACTIVE'
        """
    ).fetchall()
    for row in legacy_rows:
        uid = row["unknown_id"]
        if uid in grouped_unknowns or row["enc_blob"] is None:
            continue
        try:
            emb = decrypt_embedding(bytes(row["enc_blob"]))
        except (ValueError, InvalidBiometricToken):
            continue
        grouped_unknowns[uid] = {"unknown_id": uid, "samples": [emb]}

    unknown_gallery: list[dict[str, Any]] = []
    for entry in grouped_unknowns.values():
        entry["centroid"] = compute_l2_centroid(entry["samples"])
        unknown_gallery.append(entry)

    return student_gallery, unknown_gallery


def _match_identity(
    probe_emb: np.ndarray,
    gallery: list[dict[str, Any]],
) -> tuple[Optional[dict[str, Any]], float]:
    """Match probe against both L2-normalized centroid and highest sample similarity."""
    best_entry: Optional[dict[str, Any]] = None
    best_sim = -1.0

    for entry in gallery:
        samples: list[np.ndarray] = entry["samples"]
        if not samples:
            continue
        max_sample_sim = max(
            compute_cosine_similarity(probe_emb, s) for s in samples
        )
        centroid = entry.get("centroid")
        centroid_sim = (
            compute_cosine_similarity(probe_emb, centroid)
            if centroid is not None
            else max_sample_sim
        )
        score = max(max_sample_sim, centroid_sim)
        if score > best_sim:
            best_sim = score
            best_entry = entry

    if best_entry is None:
        return None, 0.0
    return best_entry, float(best_sim)


def _handle_student_match(
    conn: sqlite3.Connection,
    class_row: sqlite3.Row,
    now_dt: datetime,
    now_str: str,
    student_entry: dict[str, Any],
    student_sim: float,
    probe_emb: np.ndarray,
    det: dict[str, Any],
    liveness: dict[str, Any],
) -> dict[str, Any]:
    """Mark attendance, enforce Trust Score < 60 freeze, update Golden Sample, and fetch summary."""
    active_class_id = int(class_row["id"])
    student_id = student_entry["student_id"]
    quality = det["quality"]

    pre_summary = get_student_trust_summary(conn, student_id)
    freeze_msg = (
        f"{student_entry['name']}, your Trust Score has dropped below "
        f"{config.TRUST_ALERT_THRESHOLD}. Attendance frozen."
    )
    if pre_summary["trust_score"] < config.TRUST_ALERT_THRESHOLD:
        create_trust_freeze_notification_if_needed(
            conn=conn,
            student_id=student_id,
            class_id=active_class_id,
            student_name=student_entry["name"],
            usn=student_entry["usn"],
            trust_score=pre_summary["trust_score"],
        )
        return {
            "identity_type": "STUDENT",
            "student_id": student_id,
            "usn": student_entry["usn"],
            "name": student_entry["name"],
            "section": student_entry["section"],
            "unknown_id": None,
            "similarity": round(max(0.0, student_sim), 4),
            "attendance_status": "FROZEN",
            "action": "TRUST_FROZEN",
            "attendance_action": "TRUST_FROZEN",
            "trust_frozen": True,
            "announce_warning": freeze_msg,
            "warning": None,
            "shield_used": False,
            "golden_sample_updated": False,
            "trust_score": pre_summary["trust_score"],
            "current_streak": pre_summary["current_streak"],
            "available_shields": pre_summary["available_shields"],
            "is_live": True,
            "spoof_blocked": False,
            "liveness": liveness,
            "bbox": det["bbox"],
            "landmarks": det["landmarks"],
            "detection_confidence": det["confidence"],
            "quality": quality,
        }

    existing_att = conn.execute(
        """
        SELECT id, status, confidence, shield_used
        FROM attendance
        WHERE class_id = ? AND identity_type = 'STUDENT' AND identity_id = ?
        """,
        (active_class_id, student_id),
    ).fetchone()

    shield_used = False
    if existing_att is not None:
        att_status = existing_att["status"]
        shield_used = bool(existing_att["shield_used"])
        conn.execute(
            """
            UPDATE attendance
            SET last_detected_at = ?,
                confidence = MAX(COALESCE(confidence, 0.0), ?)
            WHERE id = ?
            """,
            (now_str, round(student_sim, 4), existing_att["id"]),
        )
        attendance_action = "ALREADY_MARKED"
        is_new_mark = False
    else:
        att_status = _determine_attendance_status(class_row, now_dt)
        if att_status == "PRESENT":
            record_on_time_attendance(conn, student_id, active_class_id)
        else:
            penalty = record_late_or_absent_attendance(
                conn, student_id, active_class_id, "LATE"
            )
            shield_used = bool(penalty["shield_used"])
            if int(penalty["trust"]["new_score"]) < config.TRUST_ALERT_THRESHOLD:
                create_trust_freeze_notification_if_needed(
                    conn=conn,
                    student_id=student_id,
                    class_id=active_class_id,
                    student_name=student_entry["name"],
                    usn=student_entry["usn"],
                    trust_score=int(penalty["trust"]["new_score"]),
                )
                post_frozen = get_student_trust_summary(conn, student_id)
                return {
                    "identity_type": "STUDENT",
                    "student_id": student_id,
                    "usn": student_entry["usn"],
                    "name": student_entry["name"],
                    "section": student_entry["section"],
                    "unknown_id": None,
                    "similarity": round(max(0.0, student_sim), 4),
                    "attendance_status": "FROZEN",
                    "action": "TRUST_FROZEN",
                    "attendance_action": "TRUST_FROZEN",
                    "trust_frozen": True,
                    "announce_warning": freeze_msg,
                    "warning": None,
                    "shield_used": shield_used,
                    "golden_sample_updated": False,
                    "trust_score": post_frozen["trust_score"],
                    "current_streak": post_frozen["current_streak"],
                    "available_shields": post_frozen["available_shields"],
                    "is_live": True,
                    "spoof_blocked": False,
                    "liveness": liveness,
                    "bbox": det["bbox"],
                    "landmarks": det["landmarks"],
                    "detection_confidence": det["confidence"],
                    "quality": quality,
                }

        conn.execute(
            """
            INSERT INTO attendance (
                class_id, identity_type, identity_id, status,
                first_detected_at, last_detected_at, confidence,
                needs_teacher_review, shield_used
            )
            VALUES (?, 'STUDENT', ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                active_class_id,
                student_id,
                att_status,
                now_str,
                now_str,
                round(student_sim, 4),
                1 if shield_used else 0,
            ),
        )
        attendance_action = "MARKED_NEW"
        is_new_mark = True

    golden_updated = False
    if quality["passed"]:
        golden_updated = _maybe_update_golden_sample(
            conn=conn,
            student_id=student_id,
            probe_emb=probe_emb,
            det_confidence=float(det["confidence"]),
            quality_score=float(quality["quality_score"]),
            similarity=student_sim,
            is_new_mark=is_new_mark,
        )

    trust_summary = get_student_trust_summary(conn, student_id)
    return {
        "identity_type": "STUDENT",
        "student_id": student_id,
        "usn": student_entry["usn"],
        "name": student_entry["name"],
        "section": student_entry["section"],
        "unknown_id": None,
        "similarity": round(max(0.0, student_sim), 4),
        "attendance_status": att_status,
        "action": attendance_action,
        "attendance_action": attendance_action,
        "trust_frozen": False,
        "announce_warning": None,
        "warning": None,
        "shield_used": shield_used,
        "golden_sample_updated": golden_updated,
        "trust_score": trust_summary["trust_score"],
        "current_streak": trust_summary["current_streak"],
        "available_shields": trust_summary["available_shields"],
        "is_live": True,
        "spoof_blocked": False,
        "liveness": liveness,
        "bbox": det["bbox"],
        "landmarks": det["landmarks"],
        "detection_confidence": det["confidence"],
        "quality": quality,
    }


def _handle_existing_unknown_match(
    conn: sqlite3.Connection,
    class_row: sqlite3.Row,
    now_dt: datetime,
    now_str: str,
    unknown_id: str,
    unknown_sim: float,
    probe_emb: np.ndarray,
    det: dict[str, Any],
    liveness: dict[str, Any],
    unknown_gallery: list[dict[str, Any]],
) -> dict[str, Any]:
    """Update sighting count, save diverse angle embedding if qualified, and mark attendance."""
    active_class_id = int(class_row["id"])
    quality = det["quality"]

    conn.execute(
        """
        UPDATE unknown_students
        SET last_seen = ?, detection_count = detection_count + 1
        WHERE unknown_id = ?
        """,
        (now_str, unknown_id),
    )

    # Save diverse angle/lighting sample (0.44..0.85 similarity, quality >= 0.72, max 5)
    angle_added = False
    if (
        quality["passed"]
        and config.UNKNOWN_MATCH_THRESHOLD <= unknown_sim <= config.UNKNOWN_DIVERSE_SAMPLE_MAX
        and float(quality["quality_score"]) >= config.UNKNOWN_SAMPLE_MIN_QUALITY
    ):
        sample_count = conn.execute(
            "SELECT COUNT(*) FROM unknown_face_embeddings WHERE unknown_id = ?",
            (unknown_id,),
        ).fetchone()[0]
        if sample_count < config.MAX_UNKNOWN_EMBEDDINGS:
            enc_blob = encrypt_embedding(probe_emb)
            conn.execute(
                """
                INSERT INTO unknown_face_embeddings
                    (unknown_id, encrypted_embedding, quality_score, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (unknown_id, sqlite3.Binary(enc_blob), float(quality["quality_score"]), now_str),
            )
            for item in unknown_gallery:
                if item["unknown_id"] == unknown_id:
                    item["samples"].append(probe_emb)
                    item["centroid"] = compute_l2_centroid(item["samples"])
                    break
            angle_added = True

    existing_att = conn.execute(
        """
        SELECT id, status
        FROM attendance
        WHERE class_id = ? AND identity_type = 'UNKNOWN' AND identity_id = ?
        """,
        (active_class_id, unknown_id),
    ).fetchone()

    if existing_att is not None:
        att_status = existing_att["status"]
        conn.execute(
            """
            UPDATE attendance
            SET last_detected_at = ?,
                confidence = MAX(COALESCE(confidence, 0.0), ?)
            WHERE id = ?
            """,
            (now_str, round(unknown_sim, 4), existing_att["id"]),
        )
        attendance_action = "ALREADY_MARKED"
    else:
        att_status = _determine_attendance_status(class_row, now_dt)
        conn.execute(
            """
            INSERT INTO attendance (
                class_id, identity_type, identity_id, status,
                first_detected_at, last_detected_at, confidence,
                needs_teacher_review, shield_used
            )
            VALUES (?, 'UNKNOWN', ?, ?, ?, ?, ?, 0, 0)
            """,
            (
                active_class_id,
                unknown_id,
                att_status,
                now_str,
                now_str,
                round(unknown_sim, 4),
            ),
        )
        attendance_action = "MARKED_NEW"

    return {
        "identity_type": "UNKNOWN",
        "student_id": None,
        "usn": unknown_id,
        "name": f"Unregistered ({unknown_id})",
        "section": None,
        "unknown_id": unknown_id,
        "similarity": round(max(0.0, unknown_sim), 4),
        "attendance_status": att_status,
        "action": attendance_action,
        "attendance_action": attendance_action,
        "warning": None,
        "prompt": UNRECOGNIZED_PROMPT,
        "shield_used": False,
        "golden_sample_updated": False,
        "unknown_angle_added": angle_added,
        "is_live": True,
        "spoof_blocked": False,
        "liveness": liveness,
        "bbox": det["bbox"],
        "landmarks": det["landmarks"],
        "detection_confidence": det["confidence"],
        "quality": quality,
    }


def _passes_new_id_clarity(det: dict[str, Any]) -> bool:
    """Strict gate before a frame counts toward minting a new `UNK-XXXX` ID."""
    q = det["quality"]
    return bool(
        q["passed"]
        and float(q["quality_score"]) >= config.MIN_QUALITY_SCORE_FOR_NEW_ID
        and float(det["confidence"]) >= config.MIN_DETECTION_CONFIDENCE_FOR_NEW_ID
    )


def process_attendance_scan(
    conn: sqlite3.Connection,
    image_b64: str,
    class_id: Optional[int] = None,
) -> dict[str, Any]:
    """Run unified recognition, anti-spoofing, spatial lock, and Single-ID Auto-ID."""
    t0 = time.perf_counter()
    frame = decode_base64_frame(image_b64)
    detections = detect_faces(frame)
    img_h, img_w = frame.shape[:2]

    now_dt = _now_dt()
    now_str = _now_str(now_dt)
    now_mono = time.monotonic()

    with conn:
        class_row = resolve_active_class(conn, class_id=class_id)
        active_class_id = int(class_row["id"])
        student_gallery, unknown_gallery = _load_galleries(conn)

        results: list[dict[str, Any]] = []
        used_track_ids: set[int] = set()
        matched_student_ids_in_frame: set[str] = set()
        for det in detections:
            quality = det["quality"]
            motion_sample = extract_motion_sample(frame, det["bbox"], det["landmarks"])
            track = _acquire_or_create_track(
                det["bbox"],
                motion_sample,
                now_mono,
                exclude_track_ids=used_track_ids,
            )
            used_track_ids.add(id(track))

            # 1. Passive Multi-Signal Anti-Spoofing check (requires >= LIVENESS_MIN_FRAMES)
            liveness = evaluate_liveness(
                frame,
                det["bbox"],
                det["landmarks"],
                track_history=track["motion_history"],
            )
            probe_emb = extract_embedding(frame, det["face_row"])
            best_student, student_sim = _match_identity(probe_emb, student_gallery)

            if liveness.get("verifying"):
                # Buffer clear unmatched samples while collecting 3 frames for 3D liveness
                if (
                    (best_student is None or student_sim < config.MATCH_THRESHOLD)
                    and _passes_new_id_clarity(det)
                ):
                    best_unk_pre, unk_sim_pre = _match_identity(probe_emb, unknown_gallery)
                    if best_unk_pre is None or unk_sim_pre < config.UNKNOWN_MATCH_THRESHOLD:
                        with _track_lock:
                            window = float(config.NEW_ID_CONFIRMATION_WINDOW_SECS)
                            recent_samples = [
                                s for s in track["pending_clear_samples"]
                                if (now_mono - s["ts"]) <= window
                            ]
                            if recent_samples:
                                prev_centroid = compute_l2_centroid([s["emb"] for s in recent_samples])
                                if (
                                    prev_centroid is not None
                                    and compute_cosine_similarity(probe_emb, prev_centroid)
                                    < config.UNKNOWN_MATCH_THRESHOLD
                                ):
                                    recent_samples = []
                            recent_samples.append(
                                {
                                    "ts": now_mono,
                                    "emb": probe_emb,
                                    "conf": float(det["confidence"]),
                                    "qual": float(quality["quality_score"]),
                                }
                            )
                            track["pending_clear_samples"] = recent_samples

                results.append(
                    {
                        "identity_type": "VERIFYING_LIVENESS",
                        "student_id": None,
                        "usn": None,
                        "name": None,
                        "section": None,
                        "unknown_id": None,
                        "similarity": round(max(0.0, student_sim), 4),
                        "attendance_status": None,
                        "action": "VERIFYING_LIVENESS",
                        "attendance_action": "VERIFYING_LIVENESS",
                        "warning": None,
                        "liveness_frames": len(track["motion_history"]),
                        "liveness_required_frames": config.LIVENESS_MIN_FRAMES,
                        "liveness_pending": True,
                        "shield_used": False,
                        "golden_sample_updated": False,
                        "is_live": None,
                        "spoof_blocked": False,
                        "liveness": liveness,
                        "bbox": det["bbox"],
                        "landmarks": det["landmarks"],
                        "detection_confidence": det["confidence"],
                        "quality": quality,
                    }
                )
                continue

            if not liveness["is_live"]:
                # Fake Proxy Enforcement: block attendance, clear track lock, penalize if matched
                with _track_lock:
                    track["identity_type"] = None
                    track["identity_id"] = None
                    track["identity_meta"] = None
                    track["identity_locked_at"] = 0.0
                    track["pending_clear_samples"].clear()

                spoof_reason = str(liveness.get("spoof_reason") or "spoof_detected")
                trust_penalty_payload: Optional[dict[str, Any]] = None
                matched_sid = None
                matched_usn = None
                matched_name = "Unknown"

                if best_student is not None and student_sim >= config.MATCH_THRESHOLD:
                    matched_sid = best_student["student_id"]
                    matched_usn = best_student["usn"]
                    matched_name = best_student["name"]
                    trust_penalty_payload = record_spoof_proxy_attempt(
                        conn,
                        student_id=matched_sid,
                        class_id=active_class_id,
                        spoof_reason=spoof_reason,
                        liveness_score=float(liveness["liveness_score"]),
                        similarity=student_sim,
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO audit_logs
                            (actor_type, actor_id, action, target_type, target_id, details, created_at)
                        VALUES ('SYSTEM', 'attendance_engine', 'PROXY_SPOOF_BLOCKED', 'unknown_students', 'unregistered', ?, ?)
                        """,
                        (
                            f"Blocked unregistered proxy spoof ({spoof_reason}, liveness={liveness['liveness_score']:.2f}) in class_id={active_class_id}.",
                            now_str,
                        ),
                    )

                spoof_trust_frozen = bool(
                    trust_penalty_payload and trust_penalty_payload.get("trust_frozen")
                )
                spoof_announce_warning = (
                    f"{matched_name}, your Trust Score has dropped below {config.TRUST_ALERT_THRESHOLD}. Attendance frozen."
                    if spoof_trust_frozen
                    else None
                )

                results.append(
                    {
                        "identity_type": "SPOOF_BLOCKED",
                        "student_id": matched_sid,
                        "usn": matched_usn,
                        "matched_student": matched_usn,
                        "name": matched_name,
                        "section": best_student["section"] if (best_student and matched_sid) else None,
                        "unknown_id": None,
                        "similarity": round(max(0.0, student_sim), 4),
                        "attendance_status": None,
                        "action": "PROXY_SPOOF_BLOCKED",
                        "attendance_action": "PROXY_SPOOF_BLOCKED",
                        "warning": True,
                        "spoof_reason": spoof_reason,
                        "trust_frozen": spoof_trust_frozen,
                        "announce_warning": spoof_announce_warning,
                        "shield_used": False,
                        "golden_sample_updated": False,
                        "is_live": False,
                        "spoof_blocked": True,
                        "liveness": liveness,
                        "trust_score": (
                            trust_penalty_payload["trust"]["new_score"]
                            if trust_penalty_payload
                            else None
                        ),
                        "bbox": det["bbox"],
                        "landmarks": det["landmarks"],
                        "detection_confidence": det["confidence"],
                        "quality": quality,
                    }
                )
                continue

            # 2. Registered Student Match (>= 0.52)
            if best_student is not None and student_sim >= config.MATCH_THRESHOLD:
                matched_student_ids_in_frame.add(best_student["student_id"])
                with _track_lock:
                    track["identity_type"] = "STUDENT"
                    track["identity_id"] = best_student["student_id"]
                    track["identity_meta"] = best_student
                    track["identity_locked_at"] = now_mono
                    track["pending_clear_samples"].clear()

                results.append(
                    _handle_student_match(
                        conn=conn,
                        class_row=class_row,
                        now_dt=now_dt,
                        now_str=now_str,
                        student_entry=best_student,
                        student_sim=student_sim,
                        probe_emb=probe_emb,
                        det=det,
                        liveness=liveness,
                    )
                )
                continue

            # 3. Existing Unknown Student Match (>= 0.44 via centroid or sample max)
            best_unknown, unknown_sim = _match_identity(probe_emb, unknown_gallery)
            if best_unknown is not None and unknown_sim >= config.UNKNOWN_MATCH_THRESHOLD:
                unknown_id = best_unknown["unknown_id"]
                with _track_lock:
                    track["identity_type"] = "UNKNOWN"
                    track["identity_id"] = unknown_id
                    track["identity_meta"] = best_unknown
                    track["identity_locked_at"] = now_mono
                    track["pending_clear_samples"].clear()

                results.append(
                    _handle_existing_unknown_match(
                        conn=conn,
                        class_row=class_row,
                        now_dt=now_dt,
                        now_str=now_str,
                        unknown_id=unknown_id,
                        unknown_sim=unknown_sim,
                        probe_emb=probe_emb,
                        det=det,
                        liveness=liveness,
                        unknown_gallery=unknown_gallery,
                    )
                )
                continue

            # 4. Short-term 3-second Spatial Track Lock (prevents duplicate IDs during head turns)
            with _track_lock:
                locked_type = track["identity_type"]
                locked_id = track["identity_id"]
                locked_meta = track["identity_meta"]
                lock_age = now_mono - float(track["identity_locked_at"])

            if (
                locked_type == "STUDENT"
                and locked_id
                and locked_meta
                and lock_age <= config.SPATIAL_TRACK_LOCK_SECS
                and locked_id not in matched_student_ids_in_frame
                and student_sim >= config.SIMILARITY_UNCERTAIN_MIN
            ):
                matched_student_ids_in_frame.add(locked_id)
                results.append(
                    _handle_student_match(
                        conn=conn,
                        class_row=class_row,
                        now_dt=now_dt,
                        now_str=now_str,
                        student_entry=locked_meta,
                        student_sim=max(0.0, student_sim),
                        probe_emb=probe_emb,
                        det=det,
                        liveness=liveness,
                    )
                )
                continue

            if (
                locked_type == "STUDENT"
                and (
                    student_sim < config.SIMILARITY_UNCERTAIN_MIN
                    or locked_id in matched_student_ids_in_frame
                )
            ):
                # Never carry over a registered student lock to a different/unrecognized face
                with _track_lock:
                    track["identity_type"] = None
                    track["identity_id"] = None
                    track["identity_meta"] = None
                    track["identity_locked_at"] = 0.0

            if locked_type == "UNKNOWN" and locked_id and lock_age <= config.SPATIAL_TRACK_LOCK_SECS:
                results.append(
                    _handle_existing_unknown_match(
                        conn=conn,
                        class_row=class_row,
                        now_dt=now_dt,
                        now_str=now_str,
                        unknown_id=locked_id,
                        unknown_sim=max(0.0, unknown_sim),
                        probe_emb=probe_emb,
                        det=det,
                        liveness=liveness,
                        unknown_gallery=unknown_gallery,
                    )
                )
                continue

            # 5. Unmatched live face: silent clarity filter + 5-frame confirmation buffer
            if not _passes_new_id_clarity(det):
                results.append(
                    {
                        "identity_type": "SKIPPED_UNCLEAR",
                        "student_id": None,
                        "usn": None,
                        "name": None,
                        "section": None,
                        "unknown_id": None,
                        "similarity": round(max(0.0, student_sim), 4),
                        "attendance_status": None,
                        "action": "SKIPPED_UNCLEAR",
                        "attendance_action": "SKIPPED_UNCLEAR",
                        "warning": None,
                        "shield_used": False,
                        "golden_sample_updated": False,
                        "is_live": True,
                        "spoof_blocked": False,
                        "liveness": liveness,
                        "bbox": det["bbox"],
                        "landmarks": det["landmarks"],
                        "detection_confidence": det["confidence"],
                        "quality": quality,
                    }
                )
                continue

            with _track_lock:
                # Prune expired confirmation samples outside 12-second window
                window = float(config.NEW_ID_CONFIRMATION_WINDOW_SECS)
                recent_samples = [
                    s for s in track["pending_clear_samples"]
                    if (now_mono - s["ts"]) <= window
                ]
                # Keep buffer consistent with current face if someone else stepped into bbox
                if recent_samples:
                    prev_centroid = compute_l2_centroid([s["emb"] for s in recent_samples])
                    if (
                        prev_centroid is not None
                        and compute_cosine_similarity(probe_emb, prev_centroid) < config.UNKNOWN_MATCH_THRESHOLD
                    ):
                        recent_samples = []

                recent_samples.append(
                    {
                        "ts": now_mono,
                        "emb": probe_emb,
                        "conf": float(det["confidence"]),
                        "qual": float(quality["quality_score"]),
                    }
                )
                track["pending_clear_samples"] = recent_samples
                pending_count = len(recent_samples)

            if pending_count < config.CLEAR_FRAMES_REQUIRED_FOR_NEW_ID:
                results.append(
                    {
                        "identity_type": "VERIFYING_SILENT",
                        "student_id": None,
                        "usn": None,
                        "name": None,
                        "section": None,
                        "unknown_id": None,
                        "similarity": round(max(0.0, unknown_sim), 4),
                        "attendance_status": None,
                        "action": "VERIFYING_SILENT",
                        "attendance_action": "VERIFYING_SILENT",
                        "warning": None,
                        "prompt": UNRECOGNIZED_PROMPT,
                        "pending_frames": pending_count,
                        "required_frames": config.CLEAR_FRAMES_REQUIRED_FOR_NEW_ID,
                        "shield_used": False,
                        "golden_sample_updated": False,
                        "is_live": True,
                        "spoof_blocked": False,
                        "liveness": liveness,
                        "bbox": det["bbox"],
                        "landmarks": det["landmarks"],
                        "detection_confidence": det["confidence"],
                        "quality": quality,
                    }
                )
                continue

            # 5 consecutive clear frames confirmed! Double-check centroid vs existing galleries
            with _track_lock:
                confirmed_samples = list(track["pending_clear_samples"])
                track["pending_clear_samples"] = []

            avg_emb = compute_l2_centroid([s["emb"] for s in confirmed_samples])
            if avg_emb is None:
                avg_emb = probe_emb
            best_stu_c, stu_sim_c = _match_identity(avg_emb, student_gallery)
            if best_stu_c is not None and stu_sim_c >= config.MATCH_THRESHOLD:
                matched_student_ids_in_frame.add(best_stu_c["student_id"])
                with _track_lock:
                    track["identity_type"] = "STUDENT"
                    track["identity_id"] = best_stu_c["student_id"]
                    track["identity_meta"] = best_stu_c
                    track["identity_locked_at"] = now_mono
                results.append(
                    _handle_student_match(
                        conn=conn,
                        class_row=class_row,
                        now_dt=now_dt,
                        now_str=now_str,
                        student_entry=best_stu_c,
                        student_sim=stu_sim_c,
                        probe_emb=avg_emb,
                        det=det,
                        liveness=liveness,
                    )
                )
                continue

            best_unk_c, unk_sim_c = _match_identity(avg_emb, unknown_gallery)
            if best_unk_c is not None and unk_sim_c >= config.UNKNOWN_MATCH_THRESHOLD:
                uid_c = best_unk_c["unknown_id"]
                with _track_lock:
                    track["identity_type"] = "UNKNOWN"
                    track["identity_id"] = uid_c
                    track["identity_meta"] = best_unk_c
                    track["identity_locked_at"] = now_mono
                results.append(
                    _handle_existing_unknown_match(
                        conn=conn,
                        class_row=class_row,
                        now_dt=now_dt,
                        now_str=now_str,
                        unknown_id=uid_c,
                        unknown_sim=unk_sim_c,
                        probe_emb=avg_emb,
                        det=det,
                        liveness=liveness,
                        unknown_gallery=unknown_gallery,
                    )
                )
                continue

            # Mint exactly ONE new UNK-XXXX profile from the confirmed clear frames
            unknown_id = _next_unknown_id(conn)
            best_sample = max(confirmed_samples, key=lambda s: s["qual"])
            primary_blob = encrypt_embedding(best_sample["emb"])

            conn.execute(
                """
                INSERT INTO unknown_students
                    (unknown_id, encrypted_embedding, first_seen, last_seen, detection_count, status)
                VALUES (?, ?, ?, ?, ?, 'ACTIVE')
                """,
                (unknown_id, sqlite3.Binary(primary_blob), now_str, now_str, len(confirmed_samples)),
            )

            # Store best sample + any diverse angle samples (<= 0.85 sim), keeping slots for later angles
            stored_vecs: list[np.ndarray] = []
            for sample in sorted(confirmed_samples, key=lambda s: s["qual"], reverse=True):
                if len(stored_vecs) >= config.MAX_UNKNOWN_EMBEDDINGS:
                    break
                if stored_vecs:
                    max_sim_existing = max(
                        compute_cosine_similarity(sample["emb"], sv) for sv in stored_vecs
                    )
                    if max_sim_existing > config.UNKNOWN_DIVERSE_SAMPLE_MAX:
                        continue
                enc_s = encrypt_embedding(sample["emb"])
                conn.execute(
                    """
                    INSERT INTO unknown_face_embeddings
                        (unknown_id, encrypted_embedding, quality_score, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (unknown_id, sqlite3.Binary(enc_s), sample["qual"], now_str),
                )
                stored_vecs.append(sample["emb"])

            new_unk_entry = {
                "unknown_id": unknown_id,
                "samples": stored_vecs,
                "centroid": compute_l2_centroid(stored_vecs),
            }
            unknown_gallery.append(new_unk_entry)

            with _track_lock:
                track["identity_type"] = "UNKNOWN"
                track["identity_id"] = unknown_id
                track["identity_meta"] = new_unk_entry
                track["identity_locked_at"] = now_mono

            att_status = _determine_attendance_status(class_row, now_dt)
            conn.execute(
                """
                INSERT INTO attendance (
                    class_id, identity_type, identity_id, status,
                    first_detected_at, last_detected_at, confidence,
                    needs_teacher_review, shield_used
                )
                VALUES (?, 'UNKNOWN', ?, ?, ?, ?, ?, 0, 0)
                """,
                (
                    active_class_id,
                    unknown_id,
                    att_status,
                    now_str,
                    now_str,
                    best_sample["conf"],
                ),
            )
            conn.execute(
                """
                INSERT INTO audit_logs
                    (actor_type, actor_id, action, target_type, target_id, details, created_at)
                VALUES ('SYSTEM', 'attendance_engine', 'CREATE_UNKNOWN_PROFILE', 'unknown_students', ?, ?, ?)
                """,
                (
                    unknown_id,
                    f"Auto-assigned temporary ID {unknown_id} after {len(confirmed_samples)} confirmed frames in class_id={active_class_id}.",
                    now_str,
                ),
            )

            results.append(
                {
                    "identity_type": "UNKNOWN",
                    "student_id": None,
                    "usn": unknown_id,
                    "name": f"Unregistered ({unknown_id})",
                    "section": None,
                    "unknown_id": unknown_id,
                    "similarity": 1.0,
                    "attendance_status": att_status,
                    "action": "MARKED_NEW_UNKNOWN",
                    "attendance_action": "MARKED_NEW_UNKNOWN",
                    "warning": None,
                    "prompt": UNRECOGNIZED_PROMPT,
                    "shield_used": False,
                    "golden_sample_updated": False,
                    "is_live": True,
                    "spoof_blocked": False,
                    "liveness": liveness,
                    "bbox": det["bbox"],
                    "landmarks": det["landmarks"],
                    "detection_confidence": det["confidence"],
                    "quality": quality,
                }
            )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    spoof_det = next(
        (d for d in results if d.get("action") == "PROXY_SPOOF_BLOCKED"),
        None,
    )

    response_payload: dict[str, Any] = {
        "class": {
            "id": int(class_row["id"]),
            "subject_name": class_row["subject_name"],
            "class_date": class_row["class_date"],
            "start_time": class_row["start_time"],
            "late_threshold_mins": int(class_row["late_threshold_mins"]),
        },
        "face_count": len(results),
        "detections": results,
        "frame_size": {"width": img_w, "height": img_h},
        "latency_ms": latency_ms,
    }

    if spoof_det is not None:
        response_payload["action"] = "PROXY_SPOOF_BLOCKED"
        response_payload["warning"] = True
        response_payload["spoof_reason"] = spoof_det.get("spoof_reason")
        response_payload["matched_student"] = spoof_det.get("matched_student")
    elif results:
        response_payload["action"] = results[0].get("action")
        response_payload["warning"] = None
    else:
        response_payload["action"] = "NO_FACE"
        response_payload["warning"] = None

    frozen_det = next((d for d in results if d.get("trust_frozen")), None)
    response_payload["trust_frozen"] = frozen_det is not None
    response_payload["announce_warning"] = (
        frozen_det.get("announce_warning") if frozen_det is not None else None
    )
    has_unrecognized = any(
        d.get("identity_type") in ("UNKNOWN", "VERIFYING_SILENT") for d in results
    )
    response_payload["unrecognized_prompt"] = (
        UNRECOGNIZED_PROMPT if has_unrecognized else None
    )

    return response_payload


def authenticate_student_face(
    conn: sqlite3.Connection,
    image_b64: Optional[str] = None,
    images_b64: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Authenticate a student via webcam frame(s) in RAM (registered vs unclaimed UNK-XXXX)."""
    raw_images: list[str] = []
    if isinstance(images_b64, list) and images_b64:
        raw_images = [str(x) for x in images_b64 if x]
    elif image_b64:
        raw_images = [str(image_b64)]
    if not raw_images:
        raise ValueError("Missing required field: 'image' or 'images'")

    track_history: list[dict[str, float]] = []
    embeddings: list[np.ndarray] = []
    primary_frame: Optional[np.ndarray] = None
    primary_det: Optional[dict[str, Any]] = None

    for idx, b64 in enumerate(raw_images[:5]):
        frame = decode_base64_frame(b64)
        detections = detect_faces(frame)
        if len(detections) == 0:
            raise ValueError(f"Frame {idx + 1}: No face detected in webcam frame")
        if len(detections) > 1:
            raise ValueError(
                f"Frame {idx + 1}: Multiple faces ({len(detections)}) detected. Please ensure only one face is visible."
            )
        det = detections[0]
        track_history.append(extract_motion_sample(frame, det["bbox"], det["landmarks"]))
        embeddings.append(extract_embedding(frame, det["face_row"]))
        if primary_det is None or float(det["quality"]["quality_score"]) >= float(
            primary_det["quality"]["quality_score"]
        ):
            primary_frame = frame
            primary_det = det

    assert primary_frame is not None and primary_det is not None
    history_arg = track_history if len(track_history) >= config.LIVENESS_MIN_FRAMES else None
    liveness = evaluate_liveness(
        primary_frame,
        primary_det["bbox"],
        primary_det["landmarks"],
        track_history=history_arg,
    )

    # Reject spoofs (either full multi-frame failure or single-frame spatial spoof flags)
    spoof_detected = False
    if liveness.get("verifying"):
        if liveness.get("flags") or float(liveness.get("liveness_score", 0.0)) < config.LIVENESS_THRESHOLD:
            spoof_detected = True
    elif not liveness.get("is_live"):
        spoof_detected = True

    if spoof_detected:
        flags = liveness.get("flags") or []
        spoof_reason = str(liveness.get("spoof_reason") or (flags[0] if flags else "spoof_detected"))
        return {
            "status": "SPOOF_BLOCKED",
            "spoof_reason": spoof_reason,
            "liveness": liveness,
        }

    probe_emb = compute_l2_centroid(embeddings)
    if probe_emb is None:
        probe_emb = embeddings[0]

    with conn:
        student_gallery, unknown_gallery = _load_galleries(conn)
        best_student, student_sim = _match_identity(probe_emb, student_gallery)
        if best_student is not None and student_sim >= config.MATCH_THRESHOLD:
            return {
                "status": "REGISTERED",
                "student_id": best_student["student_id"],
                "similarity": round(float(student_sim), 4),
                "liveness": liveness,
            }

        best_unknown, unknown_sim = _match_identity(probe_emb, unknown_gallery)
        now_str = _now_str()
        if best_unknown is not None and unknown_sim >= config.UNKNOWN_MATCH_THRESHOLD:
            uid = best_unknown["unknown_id"]
            conn.execute(
                """
                UPDATE unknown_students
                SET last_seen = ?, detection_count = detection_count + 1
                WHERE unknown_id = ?
                """,
                (now_str, uid),
            )
            return {
                "status": "UNCLAIMED_UNKNOWN",
                "unknown_id": uid,
                "similarity": round(float(unknown_sim), 4),
                "newly_created": False,
                "liveness": liveness,
            }

        # Brand-new live unregistered face: mint one ACTIVE UNK-XXXX profile for self-claiming
        new_uid = _next_unknown_id(conn)
        qual = float(primary_det["quality"]["quality_score"])
        enc_blob = encrypt_embedding(probe_emb)
        conn.execute(
            """
            INSERT INTO unknown_students
                (unknown_id, encrypted_embedding, first_seen, last_seen, detection_count, status)
            VALUES (?, ?, ?, ?, 1, 'ACTIVE')
            """,
            (new_uid, sqlite3.Binary(enc_blob), now_str, now_str),
        )
        conn.execute(
            """
            INSERT INTO unknown_face_embeddings
                (unknown_id, encrypted_embedding, quality_score, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (new_uid, sqlite3.Binary(enc_blob), qual, now_str),
        )
        conn.execute(
            """
            INSERT INTO audit_logs
                (actor_type, actor_id, action, target_type, target_id, details, created_at)
            VALUES ('SYSTEM', 'student_portal', 'CREATE_UNKNOWN_PROFILE', 'unknown_students', ?, ?, ?)
            """,
            (new_uid, f"Auto-assigned {new_uid} during Student Portal face login.", now_str),
        )
        return {
            "status": "UNCLAIMED_UNKNOWN",
            "unknown_id": new_uid,
            "similarity": 1.0,
            "newly_created": True,
            "liveness": liveness,
        }


def find_matching_unknown(
    conn: sqlite3.Connection,
    embeddings: list[np.ndarray],
) -> Optional[tuple[str, float]]:
    """Find the best matching `ACTIVE` unknown profile (`>= UNKNOWN_MATCH_THRESHOLD`)."""
    _, unknown_gallery = _load_galleries(conn)
    if not unknown_gallery:
        return None

    best_id: Optional[str] = None
    best_sim = 0.0
    for emb in embeddings:
        match, sim = _match_identity(emb, unknown_gallery)
        if match is not None and sim > best_sim:
            best_id = match["unknown_id"]
            best_sim = sim

    if best_id is not None and best_sim >= config.UNKNOWN_MATCH_THRESHOLD:
        return best_id, float(best_sim)
    return None


def link_unknown_to_student(
    conn: sqlite3.Connection,
    unknown_id: str,
    student_id: str,
    actor_id: str = "system",
) -> dict[str, Any]:
    """Retroactively transfer attendance, streaks, and multi-angle embeddings from `UNK-XXXX`."""
    unknown_row = conn.execute(
        "SELECT * FROM unknown_students WHERE unknown_id = ?",
        (unknown_id,),
    ).fetchone()
    if unknown_row is None:
        raise ValueError(f"Unknown profile '{unknown_id}' does not exist")
    if unknown_row["status"] != "ACTIVE":
        raise ValueError(
            f"Unknown profile '{unknown_id}' is already {unknown_row['status']}"
        )

    student_row = conn.execute(
        "SELECT * FROM students WHERE student_id = ?",
        (student_id,),
    ).fetchone()
    if student_row is None:
        raise ValueError(f"Student '{student_id}' does not exist")

    ensure_trust_and_streak_rows(conn, student_id)
    now_str = _now_str()

    # 1. Transfer historical attendance records
    unk_attendance = conn.execute(
        """
        SELECT *
        FROM attendance
        WHERE identity_type = 'UNKNOWN' AND identity_id = ?
        ORDER BY first_detected_at ASC, id ASC
        """,
        (unknown_id,),
    ).fetchall()

    transferred_count = 0
    for att in unk_attendance:
        cls_id = int(att["class_id"])
        existing_student_att = conn.execute(
            """
            SELECT *
            FROM attendance
            WHERE class_id = ? AND identity_type = 'STUDENT' AND identity_id = ?
            """,
            (cls_id, student_id),
        ).fetchone()

        note = f"Retroactively linked from {unknown_id}"
        if existing_student_att is None:
            conn.execute(
                """
                UPDATE attendance
                SET identity_type = 'STUDENT',
                    identity_id = ?,
                    notes = CASE
                        WHEN notes IS NULL OR notes = '' THEN ?
                        ELSE notes || ' | ' || ?
                    END
                WHERE id = ?
                """,
                (student_id, note, note, att["id"]),
            )
            if att["status"] == "PRESENT":
                record_on_time_attendance(conn, student_id, cls_id)
            elif att["status"] == "LATE":
                record_late_or_absent_attendance(conn, student_id, cls_id, "LATE")
        else:
            first_ts = min(existing_student_att["first_detected_at"], att["first_detected_at"])
            last_ts = max(existing_student_att["last_detected_at"], att["last_detected_at"])
            merged_status = existing_student_att["status"]
            if merged_status in ("ABSENT", "LATE") and att["status"] == "PRESENT":
                merged_status = "PRESENT"
            elif merged_status == "ABSENT" and att["status"] == "LATE":
                merged_status = "LATE"

            conn.execute(
                """
                UPDATE attendance
                SET status = ?,
                    first_detected_at = ?,
                    last_detected_at = ?,
                    notes = CASE
                        WHEN notes IS NULL OR notes = '' THEN ?
                        ELSE notes || ' | ' || ?
                    END
                WHERE id = ?
                """,
                (merged_status, first_ts, last_ts, note, note, existing_student_att["id"]),
            )
            conn.execute("DELETE FROM attendance WHERE id = ?", (att["id"],))

        transferred_count += 1

    # 2. Transfer encrypted face embeddings (prefer `unknown_face_embeddings`, fallback to legacy)
    transferred_embeddings = 0
    ufe_rows = conn.execute(
        """
        SELECT encrypted_embedding, quality_score, created_at
        FROM unknown_face_embeddings
        WHERE unknown_id = ?
        ORDER BY quality_score DESC, id ASC
        """,
        (unknown_id,),
    ).fetchall()
    for ufe in ufe_rows:
        conn.execute(
            """
            INSERT INTO face_embeddings (
                identity_type, identity_id, encrypted_embedding,
                sample_type, is_golden_sample, confidence_score, quality_score, created_at
            )
            VALUES ('STUDENT', ?, ?, 'INITIAL', 0, 0.9, ?, ?)
            """,
            (
                student_id,
                sqlite3.Binary(ufe["encrypted_embedding"]),
                float(ufe["quality_score"] or 0.75),
                ufe["created_at"],
            ),
        )
        transferred_embeddings += 1
    conn.execute("DELETE FROM unknown_face_embeddings WHERE unknown_id = ?", (unknown_id,))

    if transferred_embeddings == 0:
        cur_emb = conn.execute(
            """
            UPDATE face_embeddings
            SET identity_type = 'STUDENT',
                identity_id = ?,
                sample_type = 'INITIAL',
                is_golden_sample = 0
            WHERE identity_type = 'UNKNOWN' AND identity_id = ?
            """,
            (student_id, unknown_id),
        )
        transferred_embeddings = int(cur_emb.rowcount)
    else:
        conn.execute(
            "DELETE FROM face_embeddings WHERE identity_type = 'UNKNOWN' AND identity_id = ?",
            (unknown_id,),
        )

    if transferred_embeddings == 0 and unknown_row["encrypted_embedding"] is not None:
        conn.execute(
            """
            INSERT INTO face_embeddings (
                identity_type, identity_id, encrypted_embedding,
                sample_type, is_golden_sample, confidence_score, quality_score, created_at
            )
            VALUES ('STUDENT', ?, ?, 'INITIAL', 0, 0.9, 0.75, ?)
            """,
            (student_id, sqlite3.Binary(unknown_row["encrypted_embedding"]), now_str),
        )
        transferred_embeddings = 1

    # 3. Mark student's original_unknown_id and resolve unknown_students row
    conn.execute(
        """
        UPDATE students
        SET original_unknown_id = COALESCE(original_unknown_id, ?)
        WHERE student_id = ?
        """,
        (unknown_id, student_id),
    )
    conn.execute(
        """
        UPDATE unknown_students
        SET status = 'MERGED', merged_to_student_id = ?
        WHERE unknown_id = ?
        """,
        (student_id, unknown_id),
    )

    # 4. Record Time-Machine audit log
    conn.execute(
        """
        INSERT INTO audit_logs
            (actor_type, actor_id, action, target_type, target_id, details, created_at)
        VALUES ('TEACHER', ?, 'TIME_MACHINE_LINK', 'students', ?, ?, ?)
        """,
        (
            actor_id,
            student_id,
            (
                f"Retroactively linked {unknown_id} -> {student_id} ({student_row['usn']}): "
                f"transferred {transferred_count} attendance record(s) and "
                f"{transferred_embeddings} embedding(s)."
            ),
            now_str,
        ),
    )

    return {
        "unknown_id": unknown_id,
        "student_id": student_id,
        "usn": student_row["usn"],
        "name": student_row["full_name"],
        "transferred_attendance_count": transferred_count,
        "transferred_embeddings_count": transferred_embeddings,
        "trust_summary": get_student_trust_summary(conn, student_id),
    }
