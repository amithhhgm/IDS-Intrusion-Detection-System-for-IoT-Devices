"""Bounded alert persistence, exports, audit rotation, and JSON logging."""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import sqlite3
import threading
import tempfile
import uuid
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

ALERT_RETENTION_LIMIT = 10_000
WITHHELD_LOG_MAX_BYTES = 1_048_576
WITHHELD_LOG_BACKUPS = 1
_db_lock = threading.Lock()
_secret_pattern = re.compile(
    r"(?i)((?:password|api[_-]?key|secret|token)\s*[=:]\s*)\S+"
)

ALERT_EXPORT_FIELDS = (
    "alert_id",
    "timestamp",
    "source_ip",
    "source_mac",
    "dest_ip",
    "session_id",
    "capture_started_at",
    "first_packet_captured_at",
    "first_rule_threshold_at",
    "rule_threshold_crossed_at",
    "rule_alert_queued_at",
    "alert_recorded_at",
    "label",
    "class_name",
    "confidence",
    "ood_score",
    "severity",
    "alert_source",
    "traffic_label",
    "rule_alert",
    "needs_review",
    "needs_review_reason",
    "target_ips",
    "targets_truncated",
    "protected_target_ip",
    "evidence_strength_ratio",
    "evidence_band",
    "observed_count",
    "threshold",
    "window_seconds",
    "rate_per_second",
    "first_seen",
    "last_seen",
    "protocol_mix",
    "scanned_range",
    "port_sample",
    "mitre_attack",
    "correlation_id",
    "recommended_next_step",
    "explanation",
    "repeat_count",
)


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = _secret_pattern.sub(r"\1[REDACTED]", record.getMessage())
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, timezone.utc
            ).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
        }
        for key in (
            "event",
            "alert_id",
            "request_id",
            "session_id",
            "interface",
            "source_ip",
            "alert_type",
            "correlation_id",
            "capture_started_at",
            "first_packet_captured_at",
            "first_rule_threshold_at",
            "rule_threshold_crossed_at",
            "rule_alert_queued_at",
            "alert_recorded_at",
            "exception_type",
            "exception_message",
            "packet_context",
        ):
            value = getattr(record, key, None)
            if value is not None:
                if key == "exception_message":
                    value = _secret_pattern.sub(r"\1[REDACTED]", str(value))
                payload[key] = value
        if record.exc_info:
            payload["exception"] = _secret_pattern.sub(
                r"\1[REDACTED]", self.formatException(record.exc_info)
            )
        return json.dumps(payload, sort_keys=True)


def capture_status_path(default_path: Path) -> Path:
    configured = os.getenv("XAI_IDS_CAPTURE_STATUS_PATH")
    return Path(configured) if configured else default_path


def configure_json_logging(
    log_dir: Path,
    *,
    logger_name: str = "dashboard",
    level: str = "INFO",
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
) -> logging.Logger:
    """Configure a bounded JSON-lines rotating file handler exactly once."""
    target = logging.getLogger(logger_name)
    target.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not any(getattr(handler, "_xai_json_handler", False) for handler in target.handlers):
        log_dir.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            log_dir / f"{logger_name}.jsonl",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        handler.setFormatter(JsonLogFormatter())
        handler._xai_json_handler = True  # type: ignore[attr-defined]
        target.addHandler(handler)
    return target


def make_alert_id() -> str:
    return uuid.uuid4().hex


def _exportable_alert(alert: dict[str, Any]) -> dict[str, Any]:
    return {field: alert.get(field) for field in ALERT_EXPORT_FIELDS}


def _connect(database_path: Path) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=5.0)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS alerts (
            alert_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            alert_json TEXT NOT NULL
        )
        """
    )
    return connection


def persist_alert(
    alert: dict[str, Any],
    database_path: Path,
    *,
    retention_limit: int = ALERT_RETENTION_LIMIT,
) -> None:
    """Store safe alert metadata and prune the table to a fixed row limit."""
    if retention_limit < 1:
        raise ValueError("retention_limit must be at least 1")
    safe_alert = _exportable_alert(alert)
    safe_alert["alert_id"] = alert.get("alert_id") or make_alert_id()
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    encoded = json.dumps(safe_alert, sort_keys=True, allow_nan=False)
    with _db_lock, _connect(database_path) as connection:
        connection.execute(
            "INSERT OR REPLACE INTO alerts(alert_id, created_at, alert_json) VALUES (?, ?, ?)",
            (safe_alert["alert_id"], created_at, encoded),
        )
        connection.execute(
            """
            DELETE FROM alerts
            WHERE alert_id IN (
                SELECT alert_id FROM alerts
                ORDER BY created_at DESC, rowid DESC
                LIMIT -1 OFFSET ?
            )
            """,
            (retention_limit,),
        )


def update_alert_correlation(
    alert_id: str,
    correlation_id: str,
    database_path: Path,
    *,
    severity: str | None = None,
) -> bool:
    """Update correlation metadata on an already-persisted alert."""
    with _db_lock, _connect(database_path) as connection:
        row = connection.execute(
            "SELECT alert_json FROM alerts WHERE alert_id = ?",
            (alert_id,),
        ).fetchone()
        if row is None:
            return False
        alert = json.loads(row[0])
        changed = alert.get("correlation_id") != correlation_id
        alert["correlation_id"] = correlation_id
        if severity is not None and alert.get("severity") != severity:
            alert["severity"] = severity
            changed = True
        if changed:
            connection.execute(
                "UPDATE alerts SET alert_json = ? WHERE alert_id = ?",
                (json.dumps(alert, sort_keys=True, allow_nan=False), alert_id),
            )
        return changed


def load_alerts(database_path: Path, *, limit: int = ALERT_RETENTION_LIMIT) -> list[dict[str, Any]]:
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if not database_path.exists():
        return []
    with _db_lock, _connect(database_path) as connection:
        rows = connection.execute(
            "SELECT alert_json FROM alerts ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [json.loads(row[0]) for row in rows]


def export_alerts(database_path: Path, export_format: str) -> str:
    alerts = load_alerts(database_path)
    normalized = export_format.lower()
    if normalized == "json":
        return json.dumps(alerts, indent=2, sort_keys=True)
    if normalized == "csv":
        from io import StringIO

        output = StringIO()
        writer = csv.DictWriter(output, fieldnames=ALERT_EXPORT_FIELDS)
        writer.writeheader()
        writer.writerows(
            {
                **alert,
                "target_ips": json.dumps(alert.get("target_ips") or []),
                "port_sample": json.dumps(alert.get("port_sample") or []),
            }
            for alert in alerts
        )
        return output.getvalue()
    raise ValueError("export_format must be 'csv' or 'json'")


def publish_capture_status(status_path: Path, status: dict[str, Any]) -> None:
    """Atomically publish the dashboard capture state for the API health endpoint."""
    status_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=status_path.parent,
            prefix=f".{status_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
            json.dump(status, temporary, sort_keys=True)
        os.replace(temporary_name, status_path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


def read_capture_status(status_path: Path) -> dict[str, Any]:
    if not status_path.exists():
        return {
            "capture_status": "not_running",
            "last_packet_time": None,
            "alert_count": 0,
            "withheld_count": 0,
            "capture_metrics": {},
        }
    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "capture_status": "status_unavailable",
            "status_error": str(exc),
            "last_packet_time": None,
            "alert_count": 0,
            "withheld_count": 0,
            "capture_metrics": {},
        }
    if not isinstance(payload, dict):
        raise ValueError("capture status document must be a JSON object")
    return payload


def append_withheld_audit(
    alert: dict[str, Any],
    log_path: Path,
    *,
    max_bytes: int = WITHHELD_LOG_MAX_BYTES,
    backups: int = WITHHELD_LOG_BACKUPS,
) -> None:
    """Append metadata-only JSONL with a hard per-file size cap and rotation."""
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_ip": alert.get("source_ip"),
        "dest_ip": alert.get("dest_ip"),
        "predicted_class": alert.get("class_name"),
        "confidence": alert.get("confidence"),
        "ood_score": alert.get("ood_score"),
        "reason": alert.get("needs_review_reason") or alert.get("withheld_reason")
        or "withheld by policy",
    }
    if alert.get("target_ips") is not None:
        payload["target_ips"] = alert["target_ips"]
        payload["targets_truncated"] = bool(alert.get("targets_truncated", False))
    if alert.get("protected_target_ip") is not None:
        payload["protected_target_ip"] = alert["protected_target_ip"]
    line = (json.dumps(payload, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    if len(line) > max_bytes:
        raise ValueError("withheld-flow audit record exceeds the configured size cap")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists() and log_path.stat().st_size + len(line) > max_bytes:
        for index in range(backups, 0, -1):
            source = log_path.with_name(f"{log_path.name}.{index - 1}") if index > 1 else log_path
            destination = log_path.with_name(f"{log_path.name}.{index}")
            if source.exists():
                if destination.exists():
                    destination.unlink()
                os.replace(source, destination)
    with log_path.open("ab") as handle:
        handle.write(line)
