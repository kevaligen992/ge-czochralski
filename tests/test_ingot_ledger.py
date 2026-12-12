"""Unit tests for ingot_ledger SQLite WAL persistence, locking, idempotency, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ge_czochralski.ingot_ledger import (
    BatchCommitRecord,
    IngotCheckpoint,
    IngotLedgerService,
    LedgerError,
    OptimisticLockError,
    QuarantineRecord,
    RuleVersionRecord,
    StaleRuleVersionError,
)


def _batch(batch_id: str, ingot_id: str = "ING-L1", version: str = "rv-1", n: int = 5) -> BatchCommitRecord:
    return BatchCommitRecord(
        batch_id=batch_id,
        ingot_id=ingot_id,
        rule_version=version,
        valid_count=n,
        oxygen_sum_dec="62.5000000000",
        carbon_sum_dec="16.0000000000",
        thermal_grad_delta=0.5,
        digest_sha256="c" * 64,
    )


def _ckpt(ingot_id: str = "ING-L1", version: str = "rv-1", rev: int = 1, n: int = 5) -> IngotCheckpoint:
    return IngotCheckpoint(
        ingot_id=ingot_id,
        rule_version=version,
        revision=rev,
        valid_samples=n,
        oxygen_mean_ppm=12.5,
        carbon_mean_ppm=3.2,
        oxygen_sum_dec=f"{12.5 * n:.10f}",
        carbon_sum_dec=f"{3.2 * n:.10f}",
        thermal_grad_accum=0.5 * rev,
        digest_sha256="d" * 64,
        updated_batch_id=f"b-{rev}",
    )


class TestIngotLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = IngotLedgerService(":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def test_default_rule_version_bootstrapped_and_active(self) -> None:
        active = self.ledger.get_active_rule_version()
        self.assertEqual(active.version_id, "rv-1")
        self.assertEqual(active.status, "active")

    def test_register_and_rollback_rule_version_transitions_status(self) -> None:
        self.ledger.register_rule_version(
            RuleVersionRecord("rv-2", "active", 12.6, 3.25, 1226.0, 0.8, 4.0, 3.3),
            activate=True,
        )
        self.assertEqual(self.ledger.get_rule_version("rv-1").status, "superseded")
        self.assertEqual(self.ledger.get_active_rule_version().version_id, "rv-2")
        self.ledger.rollback_rule_version("rv-1", reason="operator_rollback")
        self.assertEqual(self.ledger.get_active_rule_version().version_id, "rv-1")
        self.assertEqual(self.ledger.get_rule_version("rv-2").status, "rolled_back")
        with self.assertRaises(StaleRuleVersionError):
            self.ledger.assert_active_rule_version("rv-2")

    def test_idempotent_batch_commit_and_optimistic_lock_enforcement(self) -> None:
        saved, replayed = self.ledger.commit_batch_checkpoint(_batch("b-1"), _ckpt(rev=1), expected_revision=0)
        self.assertFalse(replayed)
        self.assertEqual(saved.revision, 1)

        saved_dup, replayed_dup = self.ledger.commit_batch_checkpoint(
            _batch("b-1"), _ckpt(rev=2, n=10), expected_revision=1
        )
        self.assertTrue(replayed_dup)
        self.assertEqual(saved_dup.revision, 1)
        self.assertEqual(saved_dup.valid_samples, 5)

        with self.assertRaises(OptimisticLockError):
            self.ledger.commit_batch_checkpoint(_batch("b-2"), _ckpt(rev=2, n=10), expected_revision=0)

    def test_wal_file_mode_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "ingot_wal.db")
            first = IngotLedgerService(db_file)
            first.commit_batch_checkpoint(_batch("b-disk-1"), _ckpt(), expected_revision=0)
            first.record_quarantine(
                QuarantineRecord("sh-1", "b-q", "ING-L1", "rv-1", "drift", 5.2, 0.0)
            )
            first.close()

            reopened = IngotLedgerService(db_file)
            try:
                ckpt = reopened.get_checkpoint("ING-L1")
                assert ckpt is not None
                self.assertEqual(ckpt.valid_samples, 5)
                self.assertEqual(len(reopened.list_quarantines("ING-L1")), 1)
            finally:
                reopened.close()

    def test_retract_committed_batch_prevents_double_retraction(self) -> None:
        self.ledger.commit_batch_checkpoint(_batch("b-1", n=5), _ckpt(rev=1, n=5), expected_revision=0)
        rec, updated = self.ledger.retract_committed_batch("ret-1", "b-1", "late")
        self.assertEqual(rec.removed_samples, 5)
        self.assertEqual(updated.valid_samples, 0)
        self.assertEqual(updated.oxygen_mean_ppm, 0.0)
        with self.assertRaises(LedgerError):
            self.ledger.retract_committed_batch("ret-2", "b-1", "duplicate_retract")

    def test_invalid_rule_parameters_rejected(self) -> None:
        with self.assertRaises(LedgerError):
            self.ledger.register_rule_version(
                RuleVersionRecord("rv-bad", "active", 12.5, 3.2, 1225.0, 0.0, 4.0, 3.5)
            )
        with self.assertRaises(LedgerError):
            self.ledger.rollback_rule_version("rv-nonexistent")


if __name__ == "__main__":
    unittest.main()
