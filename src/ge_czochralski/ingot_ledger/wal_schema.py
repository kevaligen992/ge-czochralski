"""SQLite WAL schema definition and connection bootstrap utilities."""

from __future__ import annotations

import sqlite3

SCHEMA_STATEMENTS: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS rule_versions ("
    "version_id TEXT PRIMARY KEY, status TEXT NOT NULL, oxygen_scale_ref REAL NOT NULL, "
    "carbon_scale_ref REAL NOT NULL, temp_scale_ref REAL NOT NULL, decay_alpha REAL NOT NULL, "
    "grad_clip_limit REAL NOT NULL, drift_z_limit REAL NOT NULL, created_seq INTEGER NOT NULL, note TEXT NOT NULL DEFAULT '')",
    "CREATE TABLE IF NOT EXISTS ingot_checkpoints ("
    "ingot_id TEXT PRIMARY KEY, rule_version TEXT NOT NULL, revision INTEGER NOT NULL, "
    "valid_samples INTEGER NOT NULL, oxygen_mean_ppm REAL NOT NULL, carbon_mean_ppm REAL NOT NULL, "
    "oxygen_sum_dec TEXT NOT NULL, carbon_sum_dec TEXT NOT NULL, thermal_grad_accum REAL NOT NULL, "
    "digest_sha256 TEXT NOT NULL, updated_batch_id TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS committed_batches ("
    "batch_id TEXT PRIMARY KEY, ingot_id TEXT NOT NULL, rule_version TEXT NOT NULL, "
    "valid_count INTEGER NOT NULL, oxygen_sum_dec TEXT NOT NULL, carbon_sum_dec TEXT NOT NULL, "
    "thermal_grad_delta REAL NOT NULL, digest_sha256 TEXT NOT NULL, retracted INTEGER NOT NULL DEFAULT 0)",
    "CREATE TABLE IF NOT EXISTS quarantined_shards ("
    "shard_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, ingot_id TEXT NOT NULL, "
    "rule_version TEXT NOT NULL, reason_code TEXT NOT NULL, z_score REAL NOT NULL, applied_weight REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS retracted_batches ("
    "retraction_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, ingot_id TEXT NOT NULL, "
    "reason TEXT NOT NULL, removed_samples INTEGER NOT NULL, resulting_revision INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS drift_gate_state ("
    "ingot_id TEXT PRIMARY KEY, rule_version TEXT NOT NULL, direction INTEGER NOT NULL, "
    "streak INTEGER NOT NULL, oxygen_anchor REAL NOT NULL, carbon_anchor REAL NOT NULL, "
    "updated_batch_id TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS batch_decisions ("
    "batch_id TEXT PRIMARY KEY, ingot_id TEXT NOT NULL, rule_version TEXT NOT NULL, "
    "status TEXT NOT NULL, reason_code TEXT NOT NULL, oxygen_z REAL NOT NULL, carbon_z REAL NOT NULL, "
    "combined_z REAL NOT NULL, applied_weight REAL NOT NULL, committed INTEGER NOT NULL, "
    "shift_confirmed INTEGER NOT NULL DEFAULT 0)",
)


def open_wal_connection(db_path: str) -> sqlite3.Connection:
    """Open a SQLite connection configured for WAL mode and row dict access."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if db_path != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 3000")
    return conn


def bootstrap_schema(conn: sqlite3.Connection) -> None:
    """Create all required tables idempotently inside a transaction."""
    with conn:
        for ddl in SCHEMA_STATEMENTS:
            conn.execute(ddl)
