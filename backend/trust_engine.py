"""Trust Score, Attendance Streak, Consistency Shield, and Alert engine for Proxate."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Any, Optional

try:
    import config
except ImportError:
    from backend import config


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_trust_and_streak_rows(conn: sqlite3.Connection, student_id: str) -> None:
    """Ensure `trust_scores` and `attendance_streaks` baseline rows exist for `student_id`."""
    conn.execute(
        """
        INSERT OR IGNORE INTO trust_scores (student_id, score, alert_triggered, updated_at)
        VALUES (?, ?, 0, ?)
        """,
        (student_id, config.INITIAL_TRUST_SCORE, _now_str()),
    )
    conn.execute(
        """
        INSERT OR IGNORE INTO attendance_streaks (student_id, current_streak, longest_streak, updated_at)
        VALUES (?, 0, 0, ?)
        """,
        (student_id, _now_str()),
    )


def get_available_shields_count(conn: sqlite3.Connection, student_id: str) -> int:
    """Count unused Consistency Shields currently available to a student."""
    row = conn.execute(
        """
        SELECT COUNT(*) AS cnt
        FROM consistency_shields
        WHERE student_id = ? AND status = 'AVAILABLE'
        """,
        (student_id,),
    ).fetchone()
    return int(row["cnt"]) if row else 0


def try_consume_shield(
    conn: sqlite3.Connection,
    student_id: str,
    class_id: Optional[int],
    reason: str,
) -> Optional[int]:
    """Consume one available Consistency Shield, returning its ID or None."""
    shield = conn.execute(
        """
        SELECT id
        FROM consistency_shields
        WHERE student_id = ? AND status = 'AVAILABLE'
        ORDER BY id ASC
        LIMIT 1
        """,
        (student_id,),
    ).fetchone()
    if shield is None:
        return None

    shield_id = int(shield["id"])
    now = _now_str()
    conn.execute(
        """
        UPDATE consistency_shields
        SET status = 'USED', used_for_class_id = ?, used_at = ?
        WHERE id = ?
        """,
        (class_id, now, shield_id),
    )
    conn.execute(
        """
        INSERT INTO audit_logs (actor_type, actor_id, action, target_type, target_id, details, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "SYSTEM",
            "trust_engine",
            "CONSUME_CONSISTENCY_SHIELD",
            "consistency_shields",
            str(shield_id),
            f"Consumed Consistency Shield #{shield_id} for {student_id}: {reason}",
            now,
        ),
    )
    return shield_id


def adjust_trust_score(
    conn: sqlite3.Connection,
    student_id: str,
    delta: int,
    reason: str,
    class_id: Optional[int] = None,
    allow_shield: bool = False,
) -> dict[str, Any]:
    """Update a student's Trust Score (clamped 0..100), log history, and trigger alerts < 60."""
    ensure_trust_and_streak_rows(conn, student_id)
    now = _now_str()

    row = conn.execute(
        "SELECT score, alert_triggered FROM trust_scores WHERE student_id = ?",
        (student_id,),
    ).fetchone()
    prev_score = int(row["score"])
    prev_alert = int(row["alert_triggered"])

    if delta < 0 and allow_shield:
        shield_id = try_consume_shield(conn, student_id, class_id, reason)
        if shield_id is not None:
            conn.execute(
                """
                INSERT INTO trust_score_history
                    (student_id, class_id, delta, previous_score, new_score, reason, created_at)
                VALUES (?, ?, 0, ?, ?, ?, ?)
                """,
                (
                    student_id,
                    class_id,
                    prev_score,
                    prev_score,
                    f"{reason} [Protected by Consistency Shield #{shield_id}]",
                    now,
                ),
            )
            return {
                "previous_score": prev_score,
                "new_score": prev_score,
                "delta": 0,
                "shield_used": True,
                "shield_id": shield_id,
                "alert_triggered": bool(prev_alert),
            }

    new_score = max(0, min(100, prev_score + delta))
    actual_delta = new_score - prev_score
    below_threshold = new_score < config.TRUST_ALERT_THRESHOLD
    alert_flag = 1 if below_threshold else 0

    conn.execute(
        """
        UPDATE trust_scores
        SET score = ?, alert_triggered = ?, updated_at = ?
        WHERE student_id = ?
        """,
        (new_score, alert_flag, now, student_id),
    )
    conn.execute(
        """
        INSERT INTO trust_score_history
            (student_id, class_id, delta, previous_score, new_score, reason, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (student_id, class_id, actual_delta, prev_score, new_score, reason, now),
    )

    notification_created = False
    if below_threshold and actual_delta < 0:
        student_row = conn.execute(
            "SELECT usn, full_name FROM students WHERE student_id = ?",
            (student_id,),
        ).fetchone()
        label = (
            f"{student_row['full_name']} ({student_row['usn']})"
            if student_row
            else student_id
        )
        msg = (
            f"Trust Score Alert for {label}: score dropped from {prev_score} to {new_score} "
            f"(below threshold {config.TRUST_ALERT_THRESHOLD}). Reason: {reason}"
        )
        conn.execute(
            """
            INSERT INTO notifications
                (student_id, class_id, channel, notification_type, message, status, created_at)
            VALUES (?, ?, 'SYSTEM', 'TRUST_SCORE_ALERT', ?, 'PENDING', ?)
            """,
            (student_id, class_id, msg, now),
        )
        notification_created = True

    return {
        "previous_score": prev_score,
        "new_score": new_score,
        "delta": actual_delta,
        "shield_used": False,
        "shield_id": None,
        "alert_triggered": bool(alert_flag),
        "notification_created": notification_created,
    }


def record_on_time_attendance(
    conn: sqlite3.Connection,
    student_id: str,
    class_id: int,
) -> dict[str, Any]:
    """Increment streak, award Consistency Shield every 10 on-time attendances, and reward +1 trust."""
    ensure_trust_and_streak_rows(conn, student_id)
    now = _now_str()

    streak_row = conn.execute(
        "SELECT current_streak, longest_streak FROM attendance_streaks WHERE student_id = ?",
        (student_id,),
    ).fetchone()
    current_streak = int(streak_row["current_streak"]) + 1
    longest_streak = max(int(streak_row["longest_streak"]), current_streak)

    conn.execute(
        """
        UPDATE attendance_streaks
        SET current_streak = ?, longest_streak = ?, last_attended_class_id = ?, updated_at = ?
        WHERE student_id = ?
        """,
        (current_streak, longest_streak, class_id, now, student_id),
    )

    shield_earned = False
    if current_streak > 0 and current_streak % config.STREAK_FOR_SHIELD == 0:
        conn.execute(
            """
            INSERT INTO consistency_shields (student_id, earned_at, earned_from_streak, status)
            VALUES (?, ?, ?, 'AVAILABLE')
            """,
            (student_id, now, current_streak),
        )
        conn.execute(
            """
            INSERT INTO audit_logs (actor_type, actor_id, action, target_type, target_id, details, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "SYSTEM",
                "trust_engine",
                "EARN_CONSISTENCY_SHIELD",
                "students",
                student_id,
                f"Earned a Consistency Shield at {current_streak}-class on-time streak.",
                now,
            ),
        )
        conn.execute(
            """
            INSERT INTO notifications
                (student_id, class_id, channel, notification_type, message, status, created_at)
            VALUES (?, ?, 'SYSTEM', 'CONSISTENCY_SHIELD_EARNED', ?, 'PENDING', ?)
            """,
            (
                student_id,
                class_id,
                f"Consistency Shield earned at {current_streak} consecutive on-time attendances!",
                now,
            ),
        )
        shield_earned = True

    trust_result = adjust_trust_score(
        conn,
        student_id=student_id,
        delta=config.TRUST_REWARD_ON_TIME,
        reason="On-time attendance",
        class_id=class_id,
        allow_shield=False,
    )

    return {
        "current_streak": current_streak,
        "longest_streak": longest_streak,
        "shield_earned": shield_earned,
        "available_shields": get_available_shields_count(conn, student_id),
        "trust": trust_result,
    }


def record_late_or_absent_attendance(
    conn: sqlite3.Connection,
    student_id: str,
    class_id: int,
    event_type: str,
) -> dict[str, Any]:
    """Handle late/absence penalties (strictly -5 for ABSENT unless shielded; LATE protects/resets streak with 0 trust deduction)."""
    ensure_trust_and_streak_rows(conn, student_id)
    now = _now_str()

    penalty_map = {
        "LATE": (config.TRUST_PENALTY_LATE, "Late arrival", True),
        "ABSENT": (config.TRUST_PENALTY_ABSENT, "Unexcused absence", True),
        "LOW_CONFIDENCE": (
            config.TRUST_PENALTY_SPOOF_OR_LOW_CONF,
            "Low-confidence or spoof anomaly",
            False,
        ),
    }
    if event_type not in penalty_map:
        raise ValueError(f"Unsupported penalty event_type: {event_type}")

    delta, reason, allow_shield = penalty_map[event_type]

    if delta == 0:
        row = conn.execute(
            "SELECT score, alert_triggered FROM trust_scores WHERE student_id = ?",
            (student_id,),
        ).fetchone()
        score = int(row["score"])
        shield_id = try_consume_shield(conn, student_id, class_id, reason) if allow_shield else None
        trust_result = {
            "previous_score": score,
            "new_score": score,
            "delta": 0,
            "shield_used": shield_id is not None,
            "shield_id": shield_id,
            "alert_triggered": bool(row["alert_triggered"]),
            "notification_created": False,
        }
    else:
        trust_result = adjust_trust_score(
            conn,
            student_id=student_id,
            delta=delta,
            reason=reason,
            class_id=class_id,
            allow_shield=allow_shield,
        )

    streak_row = conn.execute(
        "SELECT current_streak, longest_streak FROM attendance_streaks WHERE student_id = ?",
        (student_id,),
    ).fetchone()
    current_streak = int(streak_row["current_streak"])
    longest_streak = int(streak_row["longest_streak"])

    if not trust_result["shield_used"] and event_type in ("LATE", "ABSENT"):
        current_streak = 0
        conn.execute(
            """
            UPDATE attendance_streaks
            SET current_streak = 0, updated_at = ?
            WHERE student_id = ?
            """,
            (now, student_id),
        )

    return {
        "current_streak": current_streak,
        "longest_streak": longest_streak,
        "shield_used": trust_result["shield_used"],
        "available_shields": get_available_shields_count(conn, student_id),
        "trust": trust_result,
    }


def record_spoof_proxy_attempt(
    conn: sqlite3.Connection,
    student_id: str,
    class_id: int,
    spoof_reason: str,
    liveness_score: float,
    similarity: float,
) -> dict[str, Any]:
    """Penalize a matched student (-10, bypassing shields) and log SPOOF_PROXY_ATTEMPT."""
    ensure_trust_and_streak_rows(conn, student_id)
    now = _now_str()

    reason = f"Proxy/spoof attempt detected ({spoof_reason}, liveness={liveness_score:.2f})"
    trust_result = adjust_trust_score(
        conn,
        student_id=student_id,
        delta=config.TRUST_PENALTY_SPOOF_OR_LOW_CONF,
        reason=reason,
        class_id=class_id,
        allow_shield=False,
    )

    student_row = conn.execute(
        "SELECT usn, full_name FROM students WHERE student_id = ?",
        (student_id,),
    ).fetchone()
    usn = student_row["usn"] if student_row else student_id
    label = (
        f"{student_row['full_name']} ({usn})"
        if student_row
        else student_id
    )
    alert_msg = (
        f"[HIGH PRIORITY] Proxy Spoof Blocked for {label} [USN={usn}]: "
        f"spoof_reason={spoof_reason}, liveness={liveness_score:.2f}, match={similarity:.2f}. "
        f"Trust score updated from {trust_result['previous_score']} to {trust_result['new_score']}."
    )
    conn.execute(
        """
        INSERT INTO notifications
            (student_id, class_id, channel, notification_type, message, status, created_at)
        VALUES (?, ?, 'SYSTEM', 'SPOOF_PROXY_ATTEMPT', ?, 'PENDING', ?)
        """,
        (student_id, class_id, alert_msg, now),
    )
    conn.execute(
        """
        INSERT INTO audit_logs
            (actor_type, actor_id, action, target_type, target_id, details, created_at)
        VALUES ('SYSTEM', 'trust_engine', 'PROXY_SPOOF_BLOCKED', 'students', ?, ?, ?)
        """,
        (student_id, alert_msg, now),
    )

    return {
        "trust": trust_result,
        "trust_frozen": trust_result["new_score"] < config.TRUST_ALERT_THRESHOLD,
        "available_shields": get_available_shields_count(conn, student_id),
    }


def create_trust_freeze_notification_if_needed(
    conn: sqlite3.Connection,
    student_id: str,
    class_id: Optional[int],
    student_name: str,
    usn: str,
    trust_score: int,
) -> bool:
    """Insert a high-priority TRUST_SCORE_ALERT notification when attendance is frozen (< 60)."""
    existing = conn.execute(
        """
        SELECT 1
        FROM notifications
        WHERE student_id = ?
          AND notification_type = 'TRUST_SCORE_ALERT'
          AND (class_id = ? OR is_read = 0)
        LIMIT 1
        """,
        (student_id, class_id),
    ).fetchone()
    if existing is not None:
        return False

    now = _now_str()
    msg = (
        f"[HIGH PRIORITY] Attendance Frozen for {student_name} ({usn}): "
        f"Trust Score is {trust_score} (below {config.TRUST_ALERT_THRESHOLD})."
    )
    conn.execute(
        """
        INSERT INTO notifications
            (student_id, class_id, channel, notification_type, message, status, created_at)
        VALUES (?, ?, 'SYSTEM', 'TRUST_SCORE_ALERT', ?, 'PENDING', ?)
        """,
        (student_id, class_id, msg, now),
    )
    conn.execute(
        """
        INSERT INTO audit_logs
            (actor_type, actor_id, action, target_type, target_id, details, created_at)
        VALUES ('SYSTEM', 'trust_engine', 'ATTENDANCE_FROZEN_ALERT', 'students', ?, ?, ?)
        """,
        (student_id, msg, now),
    )
    return True


def get_student_trust_summary(conn: sqlite3.Connection, student_id: str) -> dict[str, Any]:
    """Return current trust score, streak, freeze state, and available shields for a student."""
    ensure_trust_and_streak_rows(conn, student_id)
    trust = conn.execute(
        "SELECT score, alert_triggered FROM trust_scores WHERE student_id = ?",
        (student_id,),
    ).fetchone()
    streak = conn.execute(
        "SELECT current_streak, longest_streak FROM attendance_streaks WHERE student_id = ?",
        (student_id,),
    ).fetchone()
    score = int(trust["score"])
    return {
        "trust_score": score,
        "trust_frozen": score < config.TRUST_ALERT_THRESHOLD,
        "alert_triggered": bool(trust["alert_triggered"]),
        "current_streak": int(streak["current_streak"]),
        "longest_streak": int(streak["longest_streak"]),
        "available_shields": get_available_shields_count(conn, student_id),
    }
