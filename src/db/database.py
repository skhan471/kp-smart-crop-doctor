"""SQLite connection helper and schema initializer for KP Farm Journal."""

import os
import sqlite3
from pathlib import Path
from typing import Optional

from src import config


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS farmers (
    farmer_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    preferred_language TEXT NOT NULL CHECK (preferred_language IN ('en', 'ur', 'ps')),
    kp_agro_zone TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fields (
    field_id TEXT PRIMARY KEY,
    farmer_id TEXT NOT NULL,
    field_name TEXT NOT NULL,
    crop TEXT NOT NULL,
    sowing_date TEXT,
    area_kanal REAL,
    notes TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (farmer_id) REFERENCES farmers(farmer_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_fields_farmer ON fields(farmer_id);

CREATE TABLE IF NOT EXISTS scan_records (
    scan_id TEXT PRIMARY KEY,
    field_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    image_sha256 TEXT NOT NULL,
    quality_pass INTEGER NOT NULL CHECK (quality_pass IN (0, 1)),
    ood_flagged INTEGER NOT NULL CHECK (ood_flagged IN (0, 1)),
    predicted_class TEXT,
    top1_prob REAL,
    margin REAL,
    differential_triggered INTEGER NOT NULL CHECK (differential_triggered IN (0, 1)),
    late_blight_alert INTEGER NOT NULL CHECK (late_blight_alert IN (0, 1)),
    advisory_doc_ids_json TEXT NOT NULL,
    verification_status TEXT NOT NULL,
    farmer_notes TEXT,
    FOREIGN KEY (field_id) REFERENCES fields(field_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_scans_field_time ON scan_records(field_id, timestamp);

CREATE TABLE IF NOT EXISTS treatment_logs (
    log_id TEXT PRIMARY KEY,
    field_id TEXT NOT NULL,
    scan_id TEXT,
    action_type TEXT NOT NULL CHECK (
        action_type IN (
            'ipm_cultural',
            'irrigation',
            'fertilizer',
            'fungicide_consulted',
            'extension_visit',
            'follow_up_check'
        )
    ),
    notes TEXT NOT NULL,
    logged_at TEXT NOT NULL,
    next_reminder_date TEXT,
    FOREIGN KEY (field_id) REFERENCES fields(field_id) ON DELETE CASCADE,
    FOREIGN KEY (scan_id) REFERENCES scan_records(scan_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_treatments_field_time ON treatment_logs(field_id, logged_at);

CREATE TABLE IF NOT EXISTS agronomist_reviews (
    review_id TEXT PRIMARY KEY,
    scan_id TEXT,
    case_label TEXT NOT NULL,
    reviewer_name TEXT NOT NULL,
    reviewer_affiliation TEXT NOT NULL,
    diagnosis_accurate INTEGER NOT NULL CHECK (diagnosis_accurate BETWEEN 1 AND 5),
    ipm_safety_safe INTEGER NOT NULL CHECK (ipm_safety_safe IN (0, 1)),
    kp_zone_appropriate INTEGER NOT NULL CHECK (kp_zone_appropriate IN (0, 1)),
    language_clarity INTEGER NOT NULL CHECK (language_clarity BETWEEN 1 AND 5),
    correction_notes TEXT,
    reviewed_at TEXT NOT NULL,
    FOREIGN KEY (scan_id) REFERENCES scan_records(scan_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_reviews_time ON agronomist_reviews(reviewed_at);
"""


def resolve_database_path(db_path: Optional[Path] = None) -> Path:
    """Resolve target SQLite file path dynamically from explicit arg or FARM_JOURNAL_DB_PATH env var."""
    if db_path is not None:
        return Path(db_path)
    env_override = os.getenv("FARM_JOURNAL_DB_PATH") or os.getenv("KP_FARM_DB_PATH")
    if env_override and env_override.strip():
        return Path(env_override.strip())
    return Path(config.DATABASE_PATH)


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and dictionary-like Row factory."""
    target = resolve_database_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Optional[Path] = None) -> Path:
    """Create tables and indexes idempotently and return resolved database path."""
    target = resolve_database_path(db_path)
    with get_connection(target) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    return target
