"""Service facade for SQLite WAL rule versions, checkpoints, and isolation tables."""

from __future__ import annotations

import threading
from decimal import Decimal
from typing import Optional

from .contracts import (
    BatchCommitRecord,
    BatchDecisionRecord,
    DriftGateState,
    IngotCheckpoint,
    LedgerError,
    OptimisticLockError,
    QuarantineRecord,
    RetractionRecord,
    RuleVersionRecord,
    StaleRuleVersionError,
)
from .wal_schema import bootstrap_schema, open_wal_connection


class IngotLedgerService:
    """Thread-safe SQLite WAL ledger with optimistic locking and idempotency."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = open_wal_connection(db_path)
        bootstrap_schema(self._conn)
        self._ensure_default_rule_version()

    @property
    def db_path(self) -> str:
        return self._db_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _ensure_default_rule_version(self) -> None:
        with self._lock:
            cnt = int(self._conn.execute("SELECT COUNT(*) AS c FROM rule_versions").fetchone()["c"])
            if cnt == 0:
                default_rule = RuleVersionRecord(
                    "rv-1", "active", 12.5, 3.2, 1225.0, 0.85, 4.5, 3.5, 1, "baseline rule"
                )
                self.register_rule_version(default_rule, activate=True)

    def register_rule_version(self, rule: RuleVersionRecord, activate: bool = True) -> RuleVersionRecord:
        if rule.decay_alpha <= 0.0 or rule.decay_alpha > 1.0:
            raise LedgerError("decay_alpha must be within (0, 1]")
        if rule.grad_clip_limit <= 0.0 or rule.drift_z_limit <= 0.0:
            raise LedgerError("grad_clip_limit and drift_z_limit must be positive")
        with self._lock, self._conn:
            max_seq = int(
                self._conn.execute("SELECT COALESCE(MAX(created_seq), 0) AS m FROM rule_versions").fetchone()["m"]
            )
            if activate:
                self._conn.execute("UPDATE rule_versions SET status = 'superseded' WHERE status = 'active'")
            status = "active" if activate else rule.status
            self._conn.execute(
                "INSERT INTO rule_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    rule.version_id, status, rule.oxygen_scale_ref, rule.carbon_scale_ref,
                    rule.temp_scale_ref, rule.decay_alpha, rule.grad_clip_limit,
                    rule.drift_z_limit, max_seq + 1, rule.note,
                ),
            )
            return self.get_rule_version(rule.version_id)

    def get_rule_version(self, version_id: str) -> RuleVersionRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM rule_versions WHERE version_id = ?", (version_id,)).fetchone()
            if row is None:
                raise LedgerError(f"Unknown rule version: {version_id}")
            return RuleVersionRecord(**dict(row))

    def get_active_rule_version(self) -> RuleVersionRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM rule_versions WHERE status = 'active' ORDER BY created_seq DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise LedgerError("No active rule version configured")
            return RuleVersionRecord(**dict(row))

    def assert_active_rule_version(self, version_id: str) -> RuleVersionRecord:
        active = self.get_active_rule_version()
        if active.version_id != version_id:
            raise StaleRuleVersionError(f"Rule version '{version_id}' is not active (active: '{active.version_id}')")
        return active

    def rollback_rule_version(self, target_version: str, reason: str = "") -> RuleVersionRecord:
        with self._lock, self._conn:
            row = self._conn.execute("SELECT 1 FROM rule_versions WHERE version_id = ?", (target_version,)).fetchone()
            if row is None:
                raise LedgerError(f"Cannot rollback to unknown version: {target_version}")
            self._conn.execute(
                "UPDATE rule_versions SET status = 'rolled_back' WHERE status = 'active' AND version_id != ?",
                (target_version,),
            )
            self._conn.execute(
                "UPDATE rule_versions SET status = 'active', note = ? WHERE version_id = ?",
                (reason or f"rolled back to {target_version}", target_version),
            )
            return self.get_rule_version(target_version)

    def get_checkpoint(self, ingot_id: str) -> Optional[IngotCheckpoint]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM ingot_checkpoints WHERE ingot_id = ?", (ingot_id,)).fetchone()
            return IngotCheckpoint(**dict(row)) if row is not None else None

    def get_committed_batch(self, batch_id: str) -> Optional[BatchCommitRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM committed_batches WHERE batch_id = ?", (batch_id,)).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["retracted"] = bool(data["retracted"])
            return BatchCommitRecord(**data)

    def commit_batch_checkpoint(
        self, batch: BatchCommitRecord, checkpoint: IngotCheckpoint, expected_revision: int
    ) -> tuple[IngotCheckpoint, bool]:
        """Atomically persist batch idempotency key and checkpoint with optimistic lock."""
        with self._lock, self._conn:
            if self.get_committed_batch(batch.batch_id) is not None:
                current = self.get_checkpoint(batch.ingot_id)
                if current is None:
                    raise LedgerError(f"Missing checkpoint for committed batch {batch.batch_id}")
                return current, True
            self.assert_active_rule_version(batch.rule_version)
            cur_row = self._conn.execute(
                "SELECT revision FROM ingot_checkpoints WHERE ingot_id = ?", (checkpoint.ingot_id,)
            ).fetchone()
            if cur_row is None:
                if expected_revision != 0:
                    raise OptimisticLockError(f"Expected rev {expected_revision} for new {checkpoint.ingot_id}")
                self._conn.execute(
                    "INSERT INTO ingot_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        checkpoint.ingot_id, checkpoint.rule_version, 1, checkpoint.valid_samples,
                        checkpoint.oxygen_mean_ppm, checkpoint.carbon_mean_ppm, checkpoint.oxygen_sum_dec,
                        checkpoint.carbon_sum_dec, checkpoint.thermal_grad_accum, checkpoint.digest_sha256,
                        checkpoint.updated_batch_id,
                    ),
                )
            else:
                if int(cur_row["revision"]) != expected_revision:
                    raise OptimisticLockError(f"Revision mismatch for {checkpoint.ingot_id}")
                cur = self._conn.execute(
                    "UPDATE ingot_checkpoints SET rule_version=?, revision=?, valid_samples=?, "
                    "oxygen_mean_ppm=?, carbon_mean_ppm=?, oxygen_sum_dec=?, carbon_sum_dec=?, "
                    "thermal_grad_accum=?, digest_sha256=?, updated_batch_id=? "
                    "WHERE ingot_id=? AND revision=?",
                    (
                        checkpoint.rule_version, expected_revision + 1, checkpoint.valid_samples,
                        checkpoint.oxygen_mean_ppm, checkpoint.carbon_mean_ppm, checkpoint.oxygen_sum_dec,
                        checkpoint.carbon_sum_dec, checkpoint.thermal_grad_accum, checkpoint.digest_sha256,
                        checkpoint.updated_batch_id, checkpoint.ingot_id, expected_revision,
                    ),
                )
                if cur.rowcount != 1:
                    raise OptimisticLockError(f"Concurrent update on {checkpoint.ingot_id}")
            self._conn.execute(
                "INSERT INTO committed_batches VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (
                    batch.batch_id, batch.ingot_id, batch.rule_version, batch.valid_count,
                    batch.oxygen_sum_dec, batch.carbon_sum_dec, batch.thermal_grad_delta, batch.digest_sha256,
                ),
            )
            saved = self.get_checkpoint(checkpoint.ingot_id)
            assert saved is not None
            return saved, False

    def record_quarantine(self, record: QuarantineRecord) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO quarantined_shards VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    record.shard_id, record.batch_id, record.ingot_id, record.rule_version,
                    record.reason_code, record.z_score, record.applied_weight,
                ),
            )

    def list_quarantines(self, ingot_id: Optional[str] = None) -> list[QuarantineRecord]:
        with self._lock:
            sql = "SELECT * FROM quarantined_shards" + (" WHERE ingot_id = ?" if ingot_id else "") + " ORDER BY shard_id"
            params = (ingot_id,) if ingot_id else ()
            return [QuarantineRecord(**dict(r)) for r in self._conn.execute(sql, params).fetchall()]

    def retract_committed_batch(
        self, retraction_id: str, batch_id: str, reason: str
    ) -> tuple[RetractionRecord, IngotCheckpoint]:
        """Compensate a previously committed late/faulty batch out of the checkpoint."""
        with self._lock, self._conn:
            batch = self.get_committed_batch(batch_id)
            if batch is None or batch.retracted:
                raise LedgerError(f"Batch {batch_id} unavailable for retraction")
            ckpt = self.get_checkpoint(batch.ingot_id)
            if ckpt is None:
                raise LedgerError(f"Checkpoint missing for ingot {batch.ingot_id}")
            new_valid = max(0, ckpt.valid_samples - batch.valid_count)
            new_o_sum = Decimal(ckpt.oxygen_sum_dec) - Decimal(batch.oxygen_sum_dec)
            new_c_sum = Decimal(ckpt.carbon_sum_dec) - Decimal(batch.carbon_sum_dec)
            if new_valid == 0:
                new_o_sum, new_c_sum, new_o_mean, new_c_mean = Decimal("0"), Decimal("0"), 0.0, 0.0
            else:
                new_o_mean = float(new_o_sum / Decimal(new_valid))
                new_c_mean = float(new_c_sum / Decimal(new_valid))
            new_rev = ckpt.revision + 1
            self._conn.execute("UPDATE committed_batches SET retracted = 1 WHERE batch_id = ?", (batch_id,))
            self._conn.execute(
                "UPDATE ingot_checkpoints SET revision=?, valid_samples=?, oxygen_mean_ppm=?, "
                "carbon_mean_ppm=?, oxygen_sum_dec=?, carbon_sum_dec=?, thermal_grad_accum=?, "
                "updated_batch_id=? WHERE ingot_id=?",
                (
                    new_rev, new_valid, new_o_mean, new_c_mean, str(new_o_sum), str(new_c_sum),
                    ckpt.thermal_grad_accum - batch.thermal_grad_delta, f"retract:{batch_id}", batch.ingot_id,
                ),
            )
            self._conn.execute(
                "INSERT INTO retracted_batches VALUES (?, ?, ?, ?, ?, ?)",
                (retraction_id, batch_id, batch.ingot_id, reason, batch.valid_count, new_rev),
            )
            updated = self.get_checkpoint(batch.ingot_id)
            assert updated is not None
            return RetractionRecord(retraction_id, batch_id, batch.ingot_id, reason, batch.valid_count, new_rev), updated

    def list_retractions(self, ingot_id: Optional[str] = None) -> list[RetractionRecord]:
        with self._lock:
            sql = "SELECT * FROM retracted_batches" + (" WHERE ingot_id = ?" if ingot_id else "") + " ORDER BY retraction_id"
            params = (ingot_id,) if ingot_id else ()
            return [RetractionRecord(**dict(r)) for r in self._conn.execute(sql, params).fetchall()]

    def get_drift_gate_state(self, ingot_id: str) -> Optional[DriftGateState]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM drift_gate_state WHERE ingot_id = ?", (ingot_id,)
            ).fetchone()
            return DriftGateState(**dict(row)) if row is not None else None

    def upsert_drift_gate_state(self, state: DriftGateState) -> DriftGateState:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO drift_gate_state VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(ingot_id) DO UPDATE SET rule_version=excluded.rule_version, "
                "direction=excluded.direction, streak=excluded.streak, "
                "oxygen_anchor=excluded.oxygen_anchor, carbon_anchor=excluded.carbon_anchor, "
                "updated_batch_id=excluded.updated_batch_id",
                (
                    state.ingot_id, state.rule_version, state.direction, state.streak,
                    state.oxygen_anchor, state.carbon_anchor, state.updated_batch_id,
                ),
            )
            saved = self.get_drift_gate_state(state.ingot_id)
            assert saved is not None
            return saved

    def get_batch_decision(self, batch_id: str) -> Optional[BatchDecisionRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM batch_decisions WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            if row is None:
                return None
            return BatchDecisionRecord(**dict(row))

    def save_batch_decision(self, record: BatchDecisionRecord) -> BatchDecisionRecord:
        """Persist the original drift decision once; retries always read it back unchanged."""
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO batch_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.batch_id, record.ingot_id, record.rule_version, record.status,
                    record.reason_code, record.oxygen_z, record.carbon_z, record.combined_z,
                    record.applied_weight, record.committed, record.shift_confirmed,
                ),
            )
            saved = self.get_batch_decision(record.batch_id)
            assert saved is not None
            return saved
