"""SQLite database connection, initialization, migration, and backup utilities."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from werkzeug.security import generate_password_hash

try:
    import config
    from face_recognition.crypto_utils import InvalidBiometricToken, decrypt_bytes
except ImportError:
    from backend import config
    from backend.face_recognition.crypto_utils import InvalidBiometricToken, decrypt_bytes


def get_db_connection(db_path: Optional[Path | str] = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and Row factory enabled."""
    target_path = Path(db_path) if db_path is not None else Path(config.DATABASE_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    """Return the set of column names present on `table_name`."""
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row["name"] for row in rows}


def _apply_migrations(conn: sqlite3.Connection) -> None:
    """Apply idempotent schema migrations up to `config.SCHEMA_VERSION`."""
    applied = {
        row["version"]
        for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
    }

    if 1 not in applied:
        conn.execute(
            "INSERT INTO schema_migrations (version, description) VALUES (?, ?)",
            (1, "Initial Proxate v1 schema (13 tables)"),
        )

    # Always verify v2 columns exist (self-healing if schema_migrations v2 was recorded early)
    student_cols = _table_columns(conn, "students")
    if "email" not in student_cols:
        conn.execute("ALTER TABLE students ADD COLUMN email TEXT")
    if "section" not in student_cols:
        conn.execute("ALTER TABLE students ADD COLUMN section TEXT")

    embedding_cols = _table_columns(conn, "face_embeddings")
    if "is_golden_sample" not in embedding_cols:
        conn.execute(
            "ALTER TABLE face_embeddings ADD COLUMN is_golden_sample INTEGER NOT NULL DEFAULT 0 CHECK (is_golden_sample IN (0, 1))"
        )
        conn.execute(
            "UPDATE face_embeddings SET is_golden_sample = 1 WHERE sample_type = 'GOLDEN'"
        )

    v2_desc = "Add students.email, students.section, and face_embeddings.is_golden_sample"
    if 2 not in applied:
        conn.execute(
            "INSERT INTO schema_migrations (version, description) VALUES (?, ?)",
            (2, v2_desc),
        )
    else:
        conn.execute(
            "UPDATE schema_migrations SET description = ? WHERE version = 2",
            (v2_desc,),
        )

    # Verify v3 columns for Phase 3 (unknown_students.encrypted_embedding, face_embeddings.quality_score)
    unknown_cols = _table_columns(conn, "unknown_students")
    if "encrypted_embedding" not in unknown_cols:
        conn.execute("ALTER TABLE unknown_students ADD COLUMN encrypted_embedding BLOB")

    embedding_cols = _table_columns(conn, "face_embeddings")
    if "quality_score" not in embedding_cols:
        conn.execute(
            "ALTER TABLE face_embeddings ADD COLUMN quality_score REAL NOT NULL DEFAULT 0.0 CHECK (quality_score >= 0.0 AND quality_score <= 1.0)"
        )

    v3_desc = "Add unknown_students.encrypted_embedding and face_embeddings.quality_score"
    if 3 not in applied:
        conn.execute(
            "INSERT INTO schema_migrations (version, description) VALUES (?, ?)",
            (3, v3_desc),
        )
    else:
        conn.execute(
            "UPDATE schema_migrations SET description = ? WHERE version = 3",
            (v3_desc,),
        )

    # Migration v4: unknown_face_embeddings + migrate & deduplicate existing UNK-XXXX rows
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS unknown_face_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unknown_id TEXT NOT NULL REFERENCES unknown_students(unknown_id) ON DELETE CASCADE,
            encrypted_embedding BLOB NOT NULL,
            quality_score REAL NOT NULL DEFAULT 0.0 CHECK (quality_score >= 0.0 AND quality_score <= 1.0),
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_unknown_face_embeddings_uid
            ON unknown_face_embeddings (unknown_id)
        """
    )

    if 4 not in applied:
        _migrate_and_deduplicate_unknowns(conn)
        conn.execute(
            "INSERT INTO schema_migrations (version, description) VALUES (?, ?)",
            (
                4,
                "Add unknown_face_embeddings table, migrate UNK embeddings, and deduplicate UNK rows",
            ),
        )

    # Migration v5: students.contact_info + notifications.is_read
    student_cols = _table_columns(conn, "students")
    if "contact_info" not in student_cols:
        conn.execute("ALTER TABLE students ADD COLUMN contact_info TEXT")

    notif_cols = _table_columns(conn, "notifications")
    if "is_read" not in notif_cols:
        conn.execute(
            "ALTER TABLE notifications ADD COLUMN is_read INTEGER NOT NULL DEFAULT 0 CHECK (is_read IN (0, 1))"
        )

    if 5 not in applied:
        conn.execute(
            "INSERT INTO schema_migrations (version, description) VALUES (?, ?)",
            (5, "Add students.contact_info and notifications.is_read columns"),
        )

    # Migration v6: students.password_hash for student credential login
    student_cols = _table_columns(conn, "students")
    if "password_hash" not in student_cols:
        conn.execute("ALTER TABLE students ADD COLUMN password_hash TEXT")

    if 6 not in applied:
        conn.execute(
            "INSERT INTO schema_migrations (version, description) VALUES (?, ?)",
            (6, "Add students.password_hash column for student credential login"),
        )


def _decode_vec_safe(blob: bytes) -> Optional[np.ndarray]:
    if not blob or not config.BIOMETRIC_ENCRYPTION_KEY:
        return None
    try:
        raw = decrypt_bytes(bytes(blob), config.BIOMETRIC_ENCRYPTION_KEY)
        vec = np.frombuffer(raw, dtype=np.float32).copy()
        if vec.shape[0] != 128:
            return None
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 0 else None
    except (ValueError, InvalidBiometricToken):
        return None


def _migrate_and_deduplicate_unknowns(conn: sqlite3.Connection) -> None:
    """Copy legacy UNK embeddings into `unknown_face_embeddings` and merge duplicate UNK rows."""
    # 1. Backfill from face_embeddings(identity_type='UNKNOWN') and unknown_students.encrypted_embedding
    active_unks = conn.execute(
        """
        SELECT unknown_id, encrypted_embedding, detection_count, first_seen, last_seen
        FROM unknown_students
        WHERE status = 'ACTIVE'
        ORDER BY detection_count DESC, first_seen ASC, unknown_id ASC
        """
    ).fetchall()

    for row in active_unks:
        uid = row["unknown_id"]
        existing_cnt = conn.execute(
            "SELECT COUNT(*) FROM unknown_face_embeddings WHERE unknown_id = ?",
            (uid,),
        ).fetchone()[0]
        if existing_cnt > 0:
            continue

        fe_rows = conn.execute(
            """
            SELECT encrypted_embedding, quality_score, created_at
            FROM face_embeddings
            WHERE identity_type = 'UNKNOWN' AND identity_id = ?
            ORDER BY quality_score DESC, id ASC
            LIMIT ?
            """,
            (uid, config.MAX_UNKNOWN_EMBEDDINGS),
        ).fetchall()

        if fe_rows:
            for fe in fe_rows:
                conn.execute(
                    """
                    INSERT INTO unknown_face_embeddings
                        (unknown_id, encrypted_embedding, quality_score, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        uid,
                        sqlite3.Binary(fe["encrypted_embedding"]),
                        float(fe["quality_score"] or 0.75),
                        fe["created_at"],
                    ),
                )
        elif row["encrypted_embedding"] is not None:
            conn.execute(
                """
                INSERT INTO unknown_face_embeddings
                    (unknown_id, encrypted_embedding, quality_score, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    uid,
                    sqlite3.Binary(row["encrypted_embedding"]),
                    0.75,
                    row["first_seen"],
                ),
            )

    # 2. Deduplicate ACTIVE unknown_students test rows that belong to the same face
    kept_clusters: list[dict[str, object]] = []
    for row in active_unks:
        uid = row["unknown_id"]
        emb_rows = conn.execute(
            """
            SELECT id, encrypted_embedding, quality_score, created_at
            FROM unknown_face_embeddings
            WHERE unknown_id = ?
            """,
            (uid,),
        ).fetchall()

        vecs = []
        for er in emb_rows:
            v = _decode_vec_safe(er["encrypted_embedding"])
            if v is not None:
                vecs.append((v, er["encrypted_embedding"], float(er["quality_score"] or 0.75), er["created_at"]))

        matched_target: Optional[str] = None
        if vecs:
            for cluster in kept_clusters:
                target_vecs: list[np.ndarray] = cluster["vecs"]  # type: ignore[assignment]
                best_sim = max(
                    float(np.dot(v[0], tv))
                    for v in vecs
                    for tv in target_vecs
                )
                if best_sim >= config.UNKNOWN_MATCH_THRESHOLD:
                    matched_target = str(cluster["unknown_id"])
                    break

        if matched_target is None:
            kept_clusters.append(
                {"unknown_id": uid, "vecs": [v[0] for v in vecs]}
            )
            continue

        # Merge duplicate uid -> matched_target
        att_rows = conn.execute(
            "SELECT id, class_id, first_detected_at, last_detected_at FROM attendance WHERE identity_type = 'UNKNOWN' AND identity_id = ?",
            (uid,),
        ).fetchall()
        for att in att_rows:
            conflict = conn.execute(
                "SELECT id, first_detected_at, last_detected_at FROM attendance WHERE class_id = ? AND identity_type = 'UNKNOWN' AND identity_id = ?",
                (att["class_id"], matched_target),
            ).fetchone()
            if conflict is None:
                conn.execute(
                    "UPDATE attendance SET identity_id = ? WHERE id = ?",
                    (matched_target, att["id"]),
                )
            else:
                conn.execute(
                    "UPDATE attendance SET first_detected_at = ?, last_detected_at = ? WHERE id = ?",
                    (
                        min(conflict["first_detected_at"], att["first_detected_at"]),
                        max(conflict["last_detected_at"], att["last_detected_at"]),
                        conflict["id"],
                    ),
                )
                conn.execute("DELETE FROM attendance WHERE id = ?", (att["id"],))

        conn.execute(
            """
            UPDATE unknown_students
            SET detection_count = detection_count + ?,
                last_seen = MAX(last_seen, ?)
            WHERE unknown_id = ?
            """,
            (int(row["detection_count"]), row["last_seen"], matched_target),
        )

        # Keep up to MAX_UNKNOWN_EMBEDDINGS diverse samples
        target_count = conn.execute(
            "SELECT COUNT(*) FROM unknown_face_embeddings WHERE unknown_id = ?",
            (matched_target,),
        ).fetchone()[0]
        for v, enc_blob, q_score, c_at in vecs:
            if target_count >= config.MAX_UNKNOWN_EMBEDDINGS:
                break
            conn.execute(
                """
                INSERT INTO unknown_face_embeddings
                    (unknown_id, encrypted_embedding, quality_score, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (matched_target, sqlite3.Binary(enc_blob), q_score, c_at),
            )
            target_count += 1

        conn.execute(
            "DELETE FROM face_embeddings WHERE identity_type = 'UNKNOWN' AND identity_id = ?",
            (uid,),
        )
        conn.execute("DELETE FROM unknown_students WHERE unknown_id = ?", (uid,))


def init_db(db_path: Optional[Path | str] = None) -> None:
    """Initialize the database schema, apply migrations, and seed admin account."""
    schema_sql = Path(config.SCHEMA_PATH).read_text(encoding="utf-8")

    conn = get_db_connection(db_path)
    try:
        conn.executescript(schema_sql)
        # Ensure foreign keys remain active after executescript
        conn.execute("PRAGMA foreign_keys = ON;")

        with conn:
            _apply_migrations(conn)

            existing_admin = conn.execute(
                "SELECT id FROM teacher_accounts WHERE username = ?",
                (config.DEFAULT_ADMIN_USERNAME,),
            ).fetchone()

            if existing_admin is None:
                password_hash = generate_password_hash(config.DEFAULT_ADMIN_PASSWORD)
                conn.execute(
                    """
                    INSERT INTO teacher_accounts (username, password_hash, full_name, role, is_active)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        config.DEFAULT_ADMIN_USERNAME,
                        password_hash,
                        "Default Administrator",
                        "ADMIN",
                        1,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO audit_logs (actor_type, actor_id, action, target_type, target_id, details)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "SYSTEM",
                        "init_db",
                        "SEED_ADMIN_ACCOUNT",
                        "teacher_accounts",
                        config.DEFAULT_ADMIN_USERNAME,
                        "Seeded default teacher admin account during DB initialization.",
                    ),
                )
    finally:
        conn.close()


def get_initialized_tables(db_path: Optional[Path | str] = None) -> list[str]:
    """Return sorted list of user-created tables in the SQLite database."""
    conn = get_db_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name ASC
            """
        ).fetchall()
        return [row["name"] for row in rows]
    finally:
        conn.close()


def backup_db(
    db_path: Optional[Path | str] = None,
    backup_dir: Optional[Path | str] = None,
) -> Path:
    """Create a consistent online backup of the SQLite database and return its path."""
    source_path = Path(db_path) if db_path is not None else Path(config.DATABASE_PATH)
    if not source_path.exists():
        raise FileNotFoundError(f"Database file does not exist: {source_path}")

    target_dir = Path(backup_dir) if backup_dir is not None else Path(config.BACKUP_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    backup_path = target_dir / f"proxate_backup_{timestamp}.db"

    src_conn = get_db_connection(source_path)
    dst_conn = sqlite3.connect(str(backup_path))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    return backup_path
