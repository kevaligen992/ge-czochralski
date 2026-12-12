"""Stdlib ThreadingHTTPServer and direct-dispatch HTTP API for ge_czochralski."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from ge_czochralski.ingot_ledger import (
    IngotLedgerService,
    LedgerError,
    OptimisticLockError,
    StaleRuleVersionError,
)
from ge_czochralski.puller_audit import PullerAuditService
from ge_czochralski.puller_intake import PullerSample

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active rule version probe"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP routes"},
    {
        "method": "POST",
        "path": "/api/ingots/batches",
        "summary": "Ingest, normalize, reduce, drift-gate, and commit a puller batch",
    },
    {
        "method": "GET",
        "path": "/api/ingots/checkpoints",
        "summary": "Query ingot checkpoint, quarantines, and retractions by ingot_id",
    },
    {
        "method": "POST",
        "path": "/api/ingots/versions/rollback",
        "summary": "Rollback active rule version and isolate stale accumulators",
    },
    {
        "method": "POST",
        "path": "/api/ingots/reconcile",
        "summary": "Execute 5-mode equivalence replay and checkpoint reconciliation",
    },
)


class PullerApiApplication:
    """Testable HTTP dispatcher backed by PullerAuditService and IngotLedgerService."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._ledger = IngotLedgerService(db_path=db_path)
        self._audit = PullerAuditService(ledger=self._ledger)

    @property
    def ledger(self) -> IngotLedgerService:
        return self._ledger

    @property
    def audit(self) -> PullerAuditService:
        return self._audit

    def close(self) -> None:
        self._ledger.close()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        payload = body or {}
        try:
            if method == "GET" and path == "/healthz":
                active = self._ledger.get_active_rule_version()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "ge_czochralski",
                    "active_version": active.version_id,
                }
            if method == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}
            if method == "POST" and path == "/api/ingots/batches":
                return self._handle_post_batch(payload)
            if method == "GET" and path == "/api/ingots/checkpoints":
                return self._handle_get_checkpoint(query)
            if method == "POST" and path == "/api/ingots/versions/rollback":
                return self._handle_rollback(payload)
            if method == "POST" and path == "/api/ingots/reconcile":
                return self._handle_reconcile(payload)
            return HTTPStatus.NOT_FOUND, {"error": f"Route not found: {method} {path}"}
        except StaleRuleVersionError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "stale_rule_version"}
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "optimistic_lock_conflict"}
        except (LedgerError, KeyError, ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "invalid_request"}

    def _handle_post_batch(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = str(payload["batch_id"])
        ingot_id = str(payload["ingot_id"])
        window_start = float(payload["window_start"])
        window_end = float(payload["window_end"])
        microbatch_size = int(payload.get("batch_size", 8))
        shard_count = int(payload.get("shard_count", 2))
        rule_version = payload.get("rule_version")
        raw_samples = payload.get("samples", [])
        samples = [PullerSample.from_dict(item) for item in raw_samples]
        report = self._audit.execute_pipeline_batch(
            batch_id=batch_id,
            ingot_id=ingot_id,
            samples=samples,
            window_start=window_start,
            window_end=window_end,
            microbatch_size=microbatch_size,
            shard_count=shard_count,
            rule_version=str(rule_version) if rule_version is not None else None,
        )
        return HTTPStatus.OK, report.to_dict()

    def _handle_get_checkpoint(self, query: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        ingot_ids = query.get("ingot_id", [])
        if not ingot_ids:
            return HTTPStatus.BAD_REQUEST, {"error": "ingot_id query parameter is required"}
        ingot_id = ingot_ids[0]
        ckpt = self._ledger.get_checkpoint(ingot_id)
        quarantines = [q.to_dict() for q in self._ledger.list_quarantines(ingot_id)]
        retractions = [r.to_dict() for r in self._ledger.list_retractions(ingot_id)]
        active = self._ledger.get_active_rule_version()
        return HTTPStatus.OK, {
            "ingot_id": ingot_id,
            "active_rule_version": active.version_id,
            "checkpoint": ckpt.to_dict() if ckpt is not None else None,
            "quarantines": quarantines,
            "retractions": retractions,
        }

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        target_version = str(payload["target_version"])
        reason = str(payload.get("reason", "api_rollback"))
        report = self._audit.guard.rollback_rule_version(target_version, reason=reason)
        return HTTPStatus.OK, report.to_dict()

    def _handle_reconcile(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        ingot_id = str(payload["ingot_id"])
        window_start = float(payload.get("window_start", 0.0))
        window_end = float(payload.get("window_end", 1e9))
        microbatch_size = int(payload.get("microbatch_size", 7))
        raw_samples = payload.get("samples", [])
        samples = [PullerSample.from_dict(item) for item in raw_samples]
        replay = self._audit.run_five_mode_equivalence(
            ingot_id=ingot_id,
            samples=samples,
            window_start=window_start,
            window_end=window_end,
            microbatch_size=microbatch_size,
        )
        reconcile = self._audit.reconcile_ingot_checkpoint(
            ingot_id=ingot_id,
            reference_samples=samples,
            window_start=window_start,
            window_end=window_end,
        )
        return HTTPStatus.OK, {
            "five_mode_replay": replay.to_dict(),
            "reconciliation": reconcile.to_dict(),
        }


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18600,
    app: PullerApiApplication | None = None,
) -> tuple[ThreadingHTTPServer, PullerApiApplication]:
    """Build a ThreadingHTTPServer bound to host:port using the provided application."""
    api_app = app or PullerApiApplication(":memory:")

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            status, resp = api_app.dispatch("GET", self.path, None)
            self._send_json(status, resp)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return
            status, resp = api_app.dispatch("POST", self.path, parsed)
            self._send_json(status, resp)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    return server, api_app
