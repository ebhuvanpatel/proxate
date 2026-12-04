"""SQLite database connection, initialization, migration, and backup utilities."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from werkzeug.security import generate_password_hash

try:
    import config
except ImportError:
    from backend import config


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
