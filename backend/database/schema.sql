PRAGMA foreign_keys = ON;

-- 1. Schema migrations tracking
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 2. Teacher & admin accounts
CREATE TABLE IF NOT EXISTS teacher_accounts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    full_name TEXT NOT NULL DEFAULT 'Administrator',
    role TEXT NOT NULL DEFAULT 'ADMIN' CHECK (role IN ('ADMIN', 'TEACHER')),
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    last_login_at TEXT
);

-- 3. Unknown faces awaiting identification / promotion
CREATE TABLE IF NOT EXISTS unknown_students (
    unknown_id TEXT PRIMARY KEY,
    encrypted_embedding BLOB,
    first_seen TEXT NOT NULL DEFAULT (datetime('now')),
    last_seen TEXT NOT NULL DEFAULT (datetime('now')),
    detection_count INTEGER NOT NULL DEFAULT 1 CHECK (detection_count >= 1),
    status TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'MERGED')),
    merged_to_student_id TEXT
);

-- 3b. Diverse angle/lighting embeddings for active unknown profiles (up to 5 per UNK-XXXX)
CREATE TABLE IF NOT EXISTS unknown_face_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unknown_id TEXT NOT NULL REFERENCES unknown_students(unknown_id) ON DELETE CASCADE,
    encrypted_embedding BLOB NOT NULL,
    quality_score REAL NOT NULL DEFAULT 0.0 CHECK (quality_score >= 0.0 AND quality_score <= 1.0),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_unknown_face_embeddings_uid
    ON unknown_face_embeddings (unknown_id);

-- 4. Enrolled students
CREATE TABLE IF NOT EXISTS students (
    student_id TEXT PRIMARY KEY,
    usn TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    email TEXT,
    section TEXT,
    telegram_chat_id TEXT,
    phone TEXT,
    contact_info TEXT,
    password_hash TEXT,
    original_unknown_id TEXT REFERENCES unknown_students(unknown_id) ON DELETE SET NULL,
    consent_given INTEGER NOT NULL DEFAULT 0 CHECK (consent_given IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 5. Encrypted biometric face embeddings (ciphertext BLOB)
CREATE TABLE IF NOT EXISTS face_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    identity_type TEXT NOT NULL CHECK (identity_type IN ('UNKNOWN', 'STUDENT')),
    identity_id TEXT NOT NULL,
    encrypted_embedding BLOB NOT NULL,
    sample_type TEXT NOT NULL CHECK (sample_type IN ('INITIAL', 'GOLDEN')),
    is_golden_sample INTEGER NOT NULL DEFAULT 0 CHECK (is_golden_sample IN (0, 1)),
    confidence_score REAL NOT NULL CHECK (confidence_score >= 0.0 AND confidence_score <= 1.0),
    quality_score REAL NOT NULL DEFAULT 0.0 CHECK (quality_score >= 0.0 AND quality_score <= 1.0),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_face_embeddings_identity
    ON face_embeddings (identity_type, identity_id);

-- 6. Scheduled / active class sessions
CREATE TABLE IF NOT EXISTS classes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_name TEXT NOT NULL,
    class_date TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT,
    late_threshold_mins INTEGER NOT NULL DEFAULT 10 CHECK (late_threshold_mins >= 0),
    status TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'COMPLETED')),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_classes_date_status
    ON classes (class_date, status);

-- 7. Per-class attendance records
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    identity_type TEXT NOT NULL CHECK (identity_type IN ('UNKNOWN', 'STUDENT')),
    identity_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('PRESENT', 'LATE', 'ABSENT', 'EXCUSED')),
    first_detected_at TEXT NOT NULL DEFAULT (datetime('now')),
    last_detected_at TEXT NOT NULL DEFAULT (datetime('now')),
    confidence REAL CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)),
    needs_teacher_review INTEGER NOT NULL DEFAULT 0 CHECK (needs_teacher_review IN (0, 1)),
    shield_used INTEGER NOT NULL DEFAULT 0 CHECK (shield_used IN (0, 1)),
    notes TEXT,
    UNIQUE (class_id, identity_type, identity_id)
);

CREATE INDEX IF NOT EXISTS idx_attendance_class_status
    ON attendance (class_id, status);

-- 8. Student trust scores
CREATE TABLE IF NOT EXISTS trust_scores (
    student_id TEXT PRIMARY KEY REFERENCES students(student_id) ON DELETE CASCADE,
    score INTEGER NOT NULL DEFAULT 100 CHECK (score >= 0 AND score <= 100),
    alert_triggered INTEGER NOT NULL DEFAULT 0 CHECK (alert_triggered IN (0, 1)),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 9. Trust score audit history
CREATE TABLE IF NOT EXISTS trust_score_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    class_id INTEGER REFERENCES classes(id) ON DELETE SET NULL,
    delta INTEGER NOT NULL,
    previous_score INTEGER NOT NULL CHECK (previous_score >= 0 AND previous_score <= 100),
    new_score INTEGER NOT NULL CHECK (new_score >= 0 AND new_score <= 100),
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_trust_history_student
    ON trust_score_history (student_id, created_at);

-- 10. Student attendance streaks
CREATE TABLE IF NOT EXISTS attendance_streaks (
    student_id TEXT PRIMARY KEY REFERENCES students(student_id) ON DELETE CASCADE,
    current_streak INTEGER NOT NULL DEFAULT 0 CHECK (current_streak >= 0),
    longest_streak INTEGER NOT NULL DEFAULT 0 CHECK (longest_streak >= 0),
    last_attended_class_id INTEGER REFERENCES classes(id) ON DELETE SET NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 11. Consistency shields earned from streaks
CREATE TABLE IF NOT EXISTS consistency_shields (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    earned_at TEXT NOT NULL DEFAULT (datetime('now')),
    earned_from_streak INTEGER NOT NULL DEFAULT 10 CHECK (earned_from_streak > 0),
    status TEXT NOT NULL DEFAULT 'AVAILABLE' CHECK (status IN ('AVAILABLE', 'USED', 'EXPIRED')),
    used_for_class_id INTEGER REFERENCES classes(id) ON DELETE SET NULL,
    used_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_shields_student_status
    ON consistency_shields (student_id, status);

-- 12. Outbound notifications log (e.g., Telegram alerts)
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT REFERENCES students(student_id) ON DELETE SET NULL,
    class_id INTEGER REFERENCES classes(id) ON DELETE SET NULL,
    channel TEXT NOT NULL DEFAULT 'TELEGRAM' CHECK (channel IN ('TELEGRAM', 'SYSTEM')),
    notification_type TEXT NOT NULL,
    message TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'SENT', 'FAILED', 'SKIPPED')),
    is_read INTEGER NOT NULL DEFAULT 0 CHECK (is_read IN (0, 1)),
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    sent_at TEXT
);

-- 13. Security & action audit logs
CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_type TEXT NOT NULL CHECK (actor_type IN ('TEACHER', 'SYSTEM')),
    actor_id TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT,
    target_id TEXT,
    details TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_created_at
    ON audit_logs (created_at);
