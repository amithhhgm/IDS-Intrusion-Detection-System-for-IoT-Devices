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
        ("iot_device_ips", "192.168.1.0/24", "individual IP addresses"),
        ("iot_device_ips", "not-an-ip", "individual IP addresses"),
        ("ood_threshold", 1.1, "between 0 and 1"),
        ("flow_timeout", float("inf"), "between 5 and 3600"),
        ("scan_distinct_hosts", 0, "between 1 and 1000"),
        ("arp_spoof_threshold", 0, "ARP spoof threshold must be between 1 and 1000000"),
        ("arp_spoof_window_seconds", 0, "ARP spoof window seconds must be between 0.1 and 3600"),
        ("drop_public", "true", "must be a boolean"),
        ("capture_promiscuous", "false", "must be a boolean"),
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
                "target_ips": ["192.0.2.21", "192.0.2.22"],
                "targets_truncated": False,
            },
            database,
            retention_limit=2,
        )

    stored = load_alerts(database)
    assert {alert["alert_id"] for alert in stored} == {"fake-2", "fake-3"}
    assert all("raw_features" not in alert for alert in stored)
    assert all(alert["target_ips"] == ["192.0.2.21", "192.0.2.22"] for alert in stored)
    assert json.loads(export_alerts(database, "json")) == stored
    csv_rows = list(csv.DictReader(io.StringIO(export_alerts(database, "csv"))))
    assert {row["alert_id"] for row in csv_rows} == {"fake-2", "fake-3"}
    assert json.loads(csv_rows[0]["target_ips"]) == ["192.0.2.21", "192.0.2.22"]


def test_protected_target_is_retained_in_alert_exports_and_withheld_audit(tmp_path):
    import json

    from dashboard.production import (
        ALERT_EXPORT_FIELDS,
        append_withheld_audit,
        export_alerts,
        load_alerts,
        persist_alert,
    )

    alert = {
        "alert_id": "protected-target",
        "timestamp": "12:00:00",
        "source_ip": "192.0.2.10",
        "dest_ip": "192.0.2.20",
        "label": -2,
        "class_name": "Possible port scan (rule-based)",
        "protected_target_ip": "192.0.2.20",
        "needs_review_reason": "rule alert",
    }
    database = tmp_path / "alerts.sqlite"
    persist_alert(alert, database)

    assert "protected_target_ip" in ALERT_EXPORT_FIELDS
    assert load_alerts(database)[0]["protected_target_ip"] == "192.0.2.20"
    assert json.loads(export_alerts(database, "json"))[0]["protected_target_ip"] == "192.0.2.20"

    audit_path = tmp_path / "withheld.jsonl"
    append_withheld_audit(alert, audit_path)
    assert json.loads(audit_path.read_text())["protected_target_ip"] == "192.0.2.20"


def test_correlated_sender_mac_and_incident_id_are_exported(tmp_path):
    from dashboard.production import (
        ALERT_EXPORT_FIELDS,
        export_alerts,
        load_alerts,
        persist_alert,
        update_alert_correlation,
    )

    database = tmp_path / "alerts.sqlite"
    persist_alert(
        {
            "alert_id": "arp-alert",
            "timestamp": "12:00:00",
            "source_ip": "192.0.2.10",
            "source_mac": "00:11:22:33:44:55",
            "dest_ip": "multiple hosts",
            "label": -2,
            "class_name": "ARP sweep",
            "confidence": None,
        },
        database,
    )

    assert update_alert_correlation("arp-alert", "incident-1", database)
    assert not update_alert_correlation("arp-alert", "incident-1", database)
    stored = load_alerts(database)[0]
    assert stored["source_mac"] == "00:11:22:33:44:55"
    assert stored["correlation_id"] == "incident-1"
    assert {"source_mac", "correlation_id"} <= set(ALERT_EXPORT_FIELDS)
    assert '"correlation_id": "incident-1"' in export_alerts(database, "json")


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


def test_json_logging_preserves_safe_packet_exception_context(tmp_path):
    import json

    from dashboard.production import configure_json_logging

    logger = configure_json_logging(
        tmp_path, logger_name="test-packet-context", max_bytes=4096, backup_count=1
    )
    logger.error(
        "packet processing failed",
        extra={
            "event": "packet_processing_failed",
            "exception_type": "KeyError",
            "exception_message": "'proto'",
            "packet_context": {
                "layers": ["Ether", "IP"],
                "IP": {"src": "192.0.2.10", "dst": "192.0.2.20"},
            },
        },
    )
    for handler in logger.handlers:
        handler.flush()

    record = json.loads(
        (tmp_path / "test-packet-context.jsonl").read_text().strip()
    )
    assert record["exception_type"] == "KeyError"
    assert record["exception_message"] == "'proto'"
    assert record["packet_context"]["layers"] == ["Ether", "IP"]


def test_source_rate_limit_is_sliding_window_and_bounded():
    from collections import OrderedDict

    from dashboard.app import rate_limit_ml_alert

    recent = OrderedDict()
    for source_number in range(1000):
        alert = {"source_ip": f"192.0.2.{source_number}", "label": 1}
        assert not rate_limit_ml_alert(
            alert, recent, now=float(source_number), max_alerts=3,
            window_seconds=60, max_sources=24,
        )
    assert len(recent) <= 24
    capped_source = "192.0.2.2000"
    alert = {"source_ip": capped_source, "label": 1}
    assert not rate_limit_ml_alert(
        alert, recent, now=2000, max_alerts=2, window_seconds=60, max_sources=24
    )
    assert not rate_limit_ml_alert(
        alert, recent, now=2001, max_alerts=2, window_seconds=60, max_sources=24
    )
    assert rate_limit_ml_alert(
        alert, recent, now=2002, max_alerts=2, window_seconds=60, max_sources=24
    )
    assert not rate_limit_ml_alert(
        alert, recent, now=2062, max_alerts=2, window_seconds=60, max_sources=24
    )


def test_live_capture_queues_and_assemblers_have_hard_memory_limits():
    from dashboard.live_capture import (
        Flow,
        FlowAssembler,
        LivePacketCapture,
        PacketRecord,
        ScanHeuristic,
    )

    def packet(timestamp, source, destination):
        return PacketRecord(
            timestamp, 60, 0, source, destination, 40000, 80, 6, 20
        )

    assembler = FlowAssembler(flow_timeout=60, max_active_flows=8)
    for index in range(100):
        assembler.add_packet(
            packet(float(index), f"192.0.2.{index}", "198.51.100.2")
        )
    assert len(assembler.flows) <= 8

    heuristic = ScanHeuristic(max_sources=8)
    for index in range(1000):
        heuristic.process(
            packet(float(index), f"192.0.2.{index}", "198.51.100.2")
        )
        heuristic.process_arp_request(
            f"192.0.2.{index}", f"00:00:00:00:{index // 256:02x}:{index % 256:02x}",
            "192.0.2.1", float(index),
        )
    assert len(heuristic._packets) <= 8
    assert len(heuristic._arp_targets) <= 8
    assert len(heuristic._last_alert) <= 8
    assert len(heuristic._last_arp_alert) <= 8

    capture = LivePacketCapture(interface="fake0")
    capture._queue([
        Flow((index,), 1.0, 1.0, ("192.0.2.1", 1))
        for index in range(3000)
    ])
    assert len(capture.completed) <= 2048
    assert capture.metrics["flows_dropped_queue"] == 952


def test_flow_packet_history_is_bounded():
    from dashboard.live_capture import Flow, MAX_PACKETS_PER_FLOW, PacketRecord

    flow = Flow(("fake",), 0.0, 0.0, ("192.0.2.1", 1))
    for timestamp in range(MAX_PACKETS_PER_FLOW + 5):
        flow.add(
            PacketRecord(float(timestamp), 60, 0, "192.0.2.1", "192.0.2.2", 1, 2, 6, 20)
        )
    assert len(flow.packets) == MAX_PACKETS_PER_FLOW


def test_capture_restarts_after_failure_and_stops_gracefully(monkeypatch):
    import scapy.sendrecv

    from dashboard.live_capture import LivePacketCapture

    capture = LivePacketCapture(
        interface="fake0",
        restart_backoff_seconds=0.001,
        max_restart_backoff_seconds=0.01,
    )
    calls = []

    def fake_sniff(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise OSError("simulated capture failure")
        capture._stop.set()

    monkeypatch.setattr(scapy.sendrecv, "sniff", fake_sniff)
    capture.start()
    capture._thread.join(timeout=2)
    capture.stop()

    assert len(calls) >= 2
    assert all(call["promisc"] is False for call in calls)
    assert capture.restart_count == 1
    assert not capture.running


def test_raw_ip_interface_uses_l3_socket_and_parses_ip_packets(monkeypatch, tmp_path):
    import scapy.sendrecv
    from scapy.all import IP, TCP
    from dashboard.live_capture import LivePacketCapture

    capture = LivePacketCapture(
        interface="tailscale0",
        address_filter=lambda source, destination: True,
        restart_backoff_seconds=0.001,
        max_restart_backoff_seconds=0.01,
        lock_directory=str(tmp_path),
    )
    calls = []

    def fake_sniff(**kwargs):
        calls.append(kwargs)
        packet = IP(src="100.97.176.59", dst="100.71.117.121") / TCP(
            sport=40000, dport=22, flags="S"
        )
        packet.time = 1.0
        kwargs["prn"](packet)
        capture._stop.set()

    monkeypatch.setattr(scapy.sendrecv, "sniff", fake_sniff)
    capture.start()
    capture._thread.join(timeout=2)
    capture.stop()

    assert calls
    from scapy.supersocket import L3RawSocket
    assert calls[0]["L2socket"] is L3RawSocket
    assert capture.metrics["packets_accepted"] == 1
    completed = capture.poll_completed()
    assert len(completed) == 1
    assert completed[0].forward_endpoint == ("100.97.176.59", 40000)


def test_scan_state_survives_repeated_capture_restart_cycles(monkeypatch, tmp_path):
    import ipaddress
    import scapy.sendrecv
    from scapy.all import IP, TCP
    from dashboard.live_capture import LivePacketCapture

    capture = LivePacketCapture(
        interface="tailscale0",
        scan_distinct_hosts=20,
        scan_distinct_ports=10,
        scan_window_seconds=2.0,
        scan_allowlist=(ipaddress.ip_network("100.64.0.0/10"),),
        protected_targets=("100.71.117.121",),
        address_filter=lambda source, destination: True,
        restart_backoff_seconds=0.001,
        max_restart_backoff_seconds=0.01,
        lock_directory=str(tmp_path),
    )
    cycles = [
        range(3),
        range(3, 7),
        range(7, 11),
    ]

    def fake_sniff(**kwargs):
        cycle = cycles.pop(0)
        for index in cycle:
            packet = IP(src="100.97.176.59", dst="100.71.117.121") / TCP(
                sport=40000 + index, dport=1000 + index, flags="S"
            )
            packet.time = 1.0 + index * 0.1
            kwargs["prn"](packet)
        if cycles:
            raise OSError("simulated socket restart")
        capture._stop.set()

    monkeypatch.setattr(scapy.sendrecv, "sniff", fake_sniff)
    capture.start()
    capture._thread.join(timeout=2)
    capture.stop()

    alerts = capture.poll_rule_alerts()
    assert len(alerts) == 1
    assert alerts[0]["distinct_count"] == 11
    assert capture.restart_count == 2


def test_capture_stall_age_uses_start_time_until_first_packet():
    from dashboard.live_capture import LivePacketCapture

    capture = LivePacketCapture(interface="fake0")
    capture.started_at = 100.0
    assert capture.seconds_since_last_packet(now=135.0) == 35.0
    capture.last_packet_time = 130.0
    assert capture.seconds_since_last_packet(now=135.0) == 5.0


def test_capture_watchdog_marks_stall_and_requests_one_restart():
    from dashboard.live_capture import LivePacketCapture

    capture = LivePacketCapture(
        interface="fake0",
        stall_timeout_seconds=10.0,
        max_restart_retries=2,
    )
    capture.running = True
    capture.started_at = 100.0

    assert capture._check_for_stall(now=111.0)
    assert capture.stalled
    assert capture._restart_requested.is_set()
    assert capture.restart_count == 0

    capture._restart_requested.clear()
    capture.stall_restart_count = 1
    assert capture._check_for_stall(now=112.0)
    assert capture._restart_requested.is_set()


def test_capture_watchdog_stops_requesting_after_max_restarts():
    from dashboard.live_capture import LivePacketCapture

    capture = LivePacketCapture(
        interface="fake0",
        stall_timeout_seconds=10.0,
        max_restart_retries=1,
    )
    capture.running = True
    capture.started_at = 100.0
    capture.stall_restart_count = 1

    assert capture._check_for_stall(now=111.0)
    assert capture.stalled
    assert not capture._restart_requested.is_set()

    capture.last_packet_time = 112.0
    assert not capture._check_for_stall(now=113.0)
    assert not capture.stalled


def test_capture_status_is_available_for_health_checks(tmp_path):
    from dashboard.production import publish_capture_status, read_capture_status

    status_path = tmp_path / "capture_status.json"
    status = {
        "capture_status": "running",
        "last_packet_time": 123.0,
        "alert_count": 4,
        "withheld_count": 8,
        "capture_metrics": {"packets_captured": 10},
    }
    publish_capture_status(status_path, status)
    assert read_capture_status(status_path) == status


def test_capture_status_concurrent_writes_do_not_collide(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from dashboard.production import publish_capture_status, read_capture_status

    status_path = tmp_path / "capture_status.json"

    def publish(index):
        publish_capture_status(
            status_path,
            {
                "capture_status": "running",
                "last_packet_time": float(index),
                "alert_count": index,
            },
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(publish, range(100)))

    status = read_capture_status(status_path)
    assert status["capture_status"] == "running"
    assert 0 <= status["alert_count"] < 100


def test_capture_status_path_can_be_shared_between_containers(tmp_path, monkeypatch):
    from dashboard.production import capture_status_path

    default_path = tmp_path / "logs" / "capture_status.json"
    shared_path = tmp_path / "shared" / "capture_status.json"
    monkeypatch.setenv("XAI_IDS_CAPTURE_STATUS_PATH", str(shared_path))
    assert capture_status_path(default_path) == shared_path


def test_artifact_integrity_verifies_hashes_and_refuses_missing_or_changed_files(tmp_path):
    import json
    import hashlib

    from dashboard.artifact_integrity import REQUIRED_ARTIFACTS, verify_artifacts

    models = tmp_path / "models"
    models.mkdir()
    hashes = {}
    for name in REQUIRED_ARTIFACTS:
        contents = f"fake artifact {name}".encode()
        (models / name).write_bytes(contents)
        hashes[name] = hashlib.sha256(contents).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"algorithm": "sha256", "artifacts": hashes}))

    assert set(verify_artifacts(manifest, models)) == set(REQUIRED_ARTIFACTS)

    (models / REQUIRED_ARTIFACTS[0]).write_bytes(b"changed fake artifact")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_artifacts(manifest, models)

    (models / REQUIRED_ARTIFACTS[0]).unlink()
    with pytest.raises(RuntimeError, match="required artifact is missing"):
        verify_artifacts(manifest, models)


def test_dashboard_renders_one_live_fragment_and_one_global_importance_call():
    import re

    source = (ROOT / "dashboard" / "app.py").read_text()
    assert len(re.findall(r"^\s*dashboard_fragment\(\)$", source, re.MULTILINE)) == 1
    assert source.count("render_global_shap()") == 2  # definition and one body call
