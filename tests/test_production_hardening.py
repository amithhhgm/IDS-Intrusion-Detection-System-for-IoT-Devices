import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def valid_live_settings():
    return {
        "interface": "fake0",
        "flow_timeout": 60.0,
        "bpf_filter": "",
        "allowlist": "192.168.1.0/24",
        "denylist": "",
        "broadcast_cidrs": "255.255.255.255/32",
        "drop_public": True,
        "demo_hosts_only": True,
        "demo_hosts": "192.168.1.10",
        "ood_threshold": 0.1,
        "source_ip_windows": False,
        "source_window_packets": 10,
        "source_window_seconds": 2.0,
        "scan_distinct_hosts": 5,
        "scan_distinct_ports": 10,
        "scan_window_seconds": 2.0,
    }


def test_live_config_accepts_valid_fake_values():
    from dashboard.config_validation import validate_live_capture_settings

    assert validate_live_capture_settings(**valid_live_settings()) == []


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("interface", "", "non-empty"),
        ("allowlist", "invalid-cidr", "invalid IP address or CIDR"),
        ("demo_hosts", "192.168.1.0/24", "individual IP addresses"),
        ("ood_threshold", 1.1, "between 0 and 1"),
        ("flow_timeout", float("inf"), "between 5 and 3600"),
        ("scan_distinct_hosts", 0, "between 1 and 1000"),
        ("drop_public", "true", "must be a boolean"),
    ],
)
def test_live_config_rejects_invalid_values(field, value, message):
    from dashboard.config_validation import validate_live_capture_settings

    settings = valid_live_settings()
    settings[field] = value
    errors = validate_live_capture_settings(**settings)

    assert any(message in error for error in errors)


def test_invalid_numeric_environment_setting_is_reported_without_import_crash(monkeypatch):
    import config

    monkeypatch.setenv("XAI_IDS_SCAN_DISTINCT_HOSTS", "not-an-integer")
    reloaded = importlib.reload(config)
    try:
        assert reloaded.LIVE_SCAN_DISTINCT_HOSTS == 5
        assert any("XAI_IDS_SCAN_DISTINCT_HOSTS must be an integer" in error
                   for error in reloaded.LIVE_CONFIG_ERRORS)
    finally:
        monkeypatch.delenv("XAI_IDS_SCAN_DISTINCT_HOSTS")
        importlib.reload(config)


def test_sqlite_alert_retention_and_json_csv_exports(tmp_path):
    import csv
    import io
    import json

    from dashboard.production import export_alerts, load_alerts, persist_alert

    database = tmp_path / "alerts.sqlite"
    for number in range(4):
        persist_alert(
            {
                "alert_id": f"fake-{number}",
                "timestamp": f"12:00:0{number}",
                "source_ip": "192.0.2.10",
                "dest_ip": "192.0.2.20",
                "label": 1,
                "class_name": "FakeAttack",
                "confidence": 0.9,
                "raw_features": [number],
            },
            database,
            retention_limit=2,
        )

    stored = load_alerts(database)
    assert {alert["alert_id"] for alert in stored} == {"fake-2", "fake-3"}
    assert all("raw_features" not in alert for alert in stored)
    assert json.loads(export_alerts(database, "json")) == stored
    csv_rows = list(csv.DictReader(io.StringIO(export_alerts(database, "csv"))))
    assert {row["alert_id"] for row in csv_rows} == {"fake-2", "fake-3"}


def test_withheld_audit_rotates_and_excludes_payloads(tmp_path):
    import json

    from dashboard.production import append_withheld_audit

    path = tmp_path / "withheld.jsonl"
    audit_alert = {
        "source_ip": "192.0.2.10",
        "dest_ip": "192.0.2.20",
        "class_name": "FakeAttack",
        "confidence": 0.4,
        "ood_score": 0.3,
        "needs_review_reason": "fake reason",
        "payload": "must not appear",
        "features": [1, 2, 3],
    }
    append_withheld_audit(audit_alert, path, max_bytes=220, backups=1)
    append_withheld_audit(audit_alert, path, max_bytes=220, backups=1)

    rotated_lines = path.with_name("withheld.jsonl.1").read_text().splitlines()
    active_lines = path.read_text().splitlines()
    record = json.loads(active_lines[-1])
    assert len(active_lines) == 1
    assert len(rotated_lines) == 1
    assert {
        "timestamp", "source_ip", "dest_ip", "predicted_class",
        "confidence", "ood_score", "reason",
    } == set(record)
    assert "payload" not in path.read_text()
    assert path.stat().st_size <= 220
    assert path.with_name("withheld.jsonl.1").stat().st_size <= 220


def test_json_logging_is_structured_rotating_and_redacts_secrets(tmp_path):
    import json
    import logging

    from dashboard.production import configure_json_logging

    name = "test-json-hardening"
    logger = configure_json_logging(
        tmp_path, logger_name=name, max_bytes=220, backup_count=1
    )
    logger.warning("credential password=not-a-real-password")
    logger.info(
        "alert created",
        extra={"event": "alert_recorded", "alert_id": "fake-alert-id"},
    )
    for handler in logger.handlers:
        handler.flush()

    records = [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text().splitlines()]
    assert all({"timestamp", "level", "logger", "message"} <= record.keys() for record in records)
    assert "not-a-real-password" not in (tmp_path / f"{name}.jsonl").read_text()
    assert any(record.get("alert_id") == "fake-alert-id" for record in records)
    assert (tmp_path / f"{name}.jsonl.1").exists()
