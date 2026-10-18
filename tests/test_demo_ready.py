import os
import json
import shutil
import subprocess
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _make_demo_project(tmp_path):
    project = tmp_path / "project"
    scripts_dir = project / "scripts"
    python_dir = project / "venv" / "bin"
    dashboard_dir = project / "dashboard"
    scripts_dir.mkdir(parents=True)
    python_dir.mkdir(parents=True)
    dashboard_dir.mkdir()

    shutil.copyfile(ROOT / "scripts" / "demo_ready.sh", scripts_dir / "demo_ready.sh")
    fake_python = python_dir / "python"
    fake_python.write_text("#!/usr/bin/env bash\nexec python3 \"$@\"\n")
    fake_python.chmod(0o755)
    (dashboard_dir / "app.py").write_text(
        'WITHHELD_FLOWS_METRIC_LABEL = "N flows withheld (out-of-distribution or low confidence)"\n'
        'def should_hide_noisy_alert(alert):\n'
        '    return bool(alert.get("label", 0) > 0 and alert.get("confidence", 0.0) < 0.70)\n'
    )
    (scripts_dir / "check_live_capture.sh").write_text(
        '''#!/usr/bin/env bash
set -eu
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
printf 'Fake preflight interpreter: %s\\n' "$ROOT_DIR/venv/bin/python"
if [[ -n "${XAI_IDS_SKIP_CAPABILITY_CHECK:-}" ]]; then
    printf 'Unexpected capability-check bypass\\n'
    exit 9
fi
if [[ "${FAKE_PREFLIGHT_RESULT:-ready}" == missing-cap ]]; then
    printf 'ERROR: %s does not have cap_net_raw.\\n' "$ROOT_DIR/venv/bin/python"
    printf 'Use the provided non-root systemd unit or Docker NET_RAW-only option for live capture.\\n'
    printf 'ERROR: live capture preflight cannot sniff without cap_net_raw.\\n'
    exit 1
fi
printf 'Fake preflight passed\\n'
'''
    )
    (scripts_dir / "check_live_capture.sh").chmod(0o755)
    (project / ".env").write_text(
        "XAI_IDS_DASHBOARD_PASSWORD_HASH=fake-ready-secret\n"
        "XAI_IDS_CAPTURE_INTERFACE=fake0\n"
        "XAI_IDS_MONITOR_IP=198.51.100.10\n"
        "XAI_IDS_DEMO_HOSTS=198.51.100.10\n"
        "XAI_IDS_DEMO_HOSTS_ONLY=true\n"
        "XAI_IDS_DROP_PUBLIC=true\n"
        "XAI_IDS_OOD_THRESHOLD=0.23\n"
        "XAI_IDS_SCAN_DISTINCT_HOSTS=8\n"
        "XAI_IDS_SCAN_DISTINCT_PORTS=14\n"
        "XAI_IDS_SCAN_WINDOW_SECONDS=3.5\n"
        "XAI_IDS_CONFIDENCE_THRESHOLD=0.71\n"
    )
    return project, scripts_dir / "demo_ready.sh"


def _run_demo_ready(
    project,
    script,
    result,
    guarded_attack_alerts=0,
    stress_flow_count=50,
    production_packets=100,
    stress_age_hours=0,
    packet_accounting_matches=True,
):
    baseline_path = project / "baseline.json"
    baseline_path.write_text(json.dumps({
        "baseline_mode": "production",
        "effective_drop_public": True,
        "effective_demo_hosts_only": True,
        "capture_error": None,
        "packets_captured": production_packets,
        "arp_packets_seen": 4,
        "ip_packets_passed_filters": 96,
        "flow_count": 0,
        "packet_accounting_matches": packet_accounting_matches,
    }))
    stress_path = project / "stress.json"
    stress_path.write_text(json.dumps({
        "baseline_mode": "stress",
        "created_at": (
            datetime.now(timezone.utc) - timedelta(hours=stress_age_hours)
        ).isoformat(),
        "minimum_flows": 50,
        "flow_count": stress_flow_count,
        "capture_error": None,
        "packet_accounting_matches": packet_accounting_matches,
        "ml_attack_alert_count": guarded_attack_alerts,
        "shown_rule_alert_count": 0,
    }))
    environment = os.environ.copy()
    for key in (
        "XAI_IDS_DASHBOARD_PASSWORD_HASH", "XAI_IDS_CAPTURE_INTERFACE",
        "XAI_IDS_MONITOR_IP", "XAI_IDS_DEMO_HOSTS", "XAI_IDS_DEMO_HOSTS_ONLY",
        "XAI_IDS_DROP_PUBLIC", "XAI_IDS_OOD_THRESHOLD",
        "XAI_IDS_SCAN_DISTINCT_HOSTS", "XAI_IDS_SCAN_DISTINCT_PORTS",
        "XAI_IDS_SCAN_WINDOW_SECONDS", "XAI_IDS_CONFIDENCE_THRESHOLD",
        "XAI_IDS_BENIGN_STRESS_REPORT", "XAI_IDS_BENIGN_STRESS_MAX_AGE_HOURS",
    ):
        environment.pop(key, None)
    environment["XAI_IDS_SKIP_CAPABILITY_CHECK"] = "true"
    environment["XAI_IDS_BENIGN_CALIBRATION_REPORT"] = str(baseline_path)
    environment["XAI_IDS_BENIGN_STRESS_REPORT"] = str(stress_path)
    environment["FAKE_PREFLIGHT_RESULT"] = result
    return subprocess.run(
        ["bash", str(script)],
        cwd=project,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_demo_ready_reports_ready_with_effective_settings_and_no_secret(tmp_path):
    project, script = _make_demo_project(tmp_path)

    result = _run_demo_ready(project, script, "ready")

    assert result.returncode == 0
    assert result.stdout.splitlines()[-1] == "DEMO READY"
    assert "interface: fake0" in result.stdout
    assert "monitor IP: 198.51.100.10" in result.stdout
    assert "demo hosts: 198.51.100.10" in result.stdout
    assert "demo-hosts-only: true" in result.stdout
    assert "drop-public: true" in result.stdout
    assert "OOD threshold: 0.23" in result.stdout
    assert "scan distinct hosts: 8" in result.stdout
    assert "scan distinct ports: 14" in result.stdout
    assert "scan window seconds: 3.5" in result.stdout
    assert "confidence review threshold: 0.71" in result.stdout
    assert "withheld-flows counter: confirmed" in result.stdout
    assert "production baseline: capture working; flows=0" in result.stdout
    assert "stress baseline: passed (50 flows; zero shown ML/rule alerts" in result.stdout
    assert "fake-ready-secret" not in result.stdout + result.stderr


def test_demo_ready_reports_least_privilege_option_when_capability_missing(tmp_path):
    project, script = _make_demo_project(tmp_path)

    result = _run_demo_ready(project, script, "missing-cap")

    assert result.returncode != 0
    assert result.stdout.splitlines()[-1] == (
        "DEMO NOT READY: configure the provided non-root systemd unit or Docker NET_RAW-only option for live capture"
    )
    assert "Unexpected capability-check bypass" not in result.stdout
    assert "fake-ready-secret" not in result.stdout + result.stderr


def test_demo_ready_fails_when_benign_baseline_has_guarded_attack(tmp_path):
    project, script = _make_demo_project(tmp_path)

    result = _run_demo_ready(project, script, "ready", guarded_attack_alerts=1)

    assert result.returncode != 0
    assert "stress baseline: FAILED (ML attack alerts=1, rule alerts=0)" in result.stdout
    assert result.stdout.splitlines()[-1] == (
        "DEMO NOT READY: production or stress benign baseline is missing, failed, inconclusive, or stale"
    )


def test_demo_ready_reports_stress_baseline_inconclusive_below_minimum(tmp_path):
    project, script = _make_demo_project(tmp_path)

    result = _run_demo_ready(project, script, "ready", stress_flow_count=49)

    assert result.returncode != 0
    assert "stress baseline: INCONCLUSIVE (49/50 minimum flows)" in result.stdout


def test_demo_ready_requires_a_working_production_capture(tmp_path):
    project, script = _make_demo_project(tmp_path)

    result = _run_demo_ready(project, script, "ready", production_packets=0)

    assert result.returncode != 0
    assert "production baseline: FAILED (capture error or no packets captured)" in result.stdout


def test_demo_ready_rejects_unreconciled_packet_counters(tmp_path):
    project, script = _make_demo_project(tmp_path)

    result = _run_demo_ready(
        project, script, "ready", packet_accounting_matches=False
    )

    assert result.returncode != 0
    assert "production baseline: FAILED (packet drop counters do not reconcile)" in result.stdout
    assert "stress baseline: FAILED (packet drop counters do not reconcile)" in result.stdout


def test_demo_ready_rejects_stale_stress_report(tmp_path):
    project, script = _make_demo_project(tmp_path)

    result = _run_demo_ready(
        project, script, "ready", stress_age_hours=25
    )

    assert result.returncode != 0
    assert "stress baseline: FAILED (stale or invalid timestamp; age=25.00 hours)" in result.stdout


def test_benign_calibration_uses_live_attack_gates():
    from calibrate_benign import is_guarded_attack

    assert is_guarded_attack(3, 0.70, False, False, False, False)
    assert not is_guarded_attack(0, 0.99, False, False, False, False)
    assert not is_guarded_attack(3, 0.69, False, False, False, False)
    assert not is_guarded_attack(3, 0.99, True, False, False, False)
    assert not is_guarded_attack(3, 0.99, False, True, False, False)
    assert not is_guarded_attack(3, 0.99, False, False, True, False)
    assert not is_guarded_attack(3, 0.99, False, False, False, True)


def test_benign_calibration_serializes_bounded_record_queues():
    from calibrate_benign import _json_ready_records

    records = deque([{"source_ip": "192.0.2.1"}], maxlen=10)
    rule_records = deque([{"alert_type": "test rule"}], maxlen=10)

    serialized = json.dumps(_json_ready_records(records, rule_records))

    assert json.loads(serialized) == {
        "flows": [{"source_ip": "192.0.2.1"}],
        "rule_alerts": [{"alert_type": "test rule"}],
    }


def test_stress_filter_overrides_are_local_to_measurement_mode():
    import config
    from calibrate_benign import calibration_filter_settings

    original_drop_public = config.LIVE_CAPTURE_DROP_PUBLIC
    original_demo_hosts_only = config.LIVE_DEMO_HOSTS_ONLY

    assert calibration_filter_settings(
        stress=True, drop_public=True, demo_hosts_only=True
    ) == (False, False)
    assert calibration_filter_settings(
        stress=False, drop_public=True, demo_hosts_only=True
    ) == (True, True)
    assert config.LIVE_CAPTURE_DROP_PUBLIC is original_drop_public
    assert config.LIVE_DEMO_HOSTS_ONLY is original_demo_hosts_only


def test_stress_mode_defaults_to_50_minimum_flows(monkeypatch):
    import sys
    from calibrate_benign import parse_args

    monkeypatch.setattr(sys, "argv", ["calibrate_benign.py", "--stress"])

    args = parse_args()

    assert args.stress
    assert args.minimum_flows == 50