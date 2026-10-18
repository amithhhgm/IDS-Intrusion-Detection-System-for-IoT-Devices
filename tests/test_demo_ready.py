import os
import json
import shutil
import subprocess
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


def _run_demo_ready(project, script, result, guarded_attack_alerts=0):
    baseline_path = project / "baseline.json"
    baseline_path.write_text(json.dumps({
        "demo_ready": guarded_attack_alerts == 0,
        "guarded_attack_alerts": guarded_attack_alerts,
    }))
    environment = os.environ.copy()
    for key in (
        "XAI_IDS_DASHBOARD_PASSWORD_HASH", "XAI_IDS_CAPTURE_INTERFACE",
        "XAI_IDS_MONITOR_IP", "XAI_IDS_DEMO_HOSTS", "XAI_IDS_DEMO_HOSTS_ONLY",
        "XAI_IDS_DROP_PUBLIC", "XAI_IDS_OOD_THRESHOLD",
        "XAI_IDS_SCAN_DISTINCT_HOSTS", "XAI_IDS_SCAN_DISTINCT_PORTS",
        "XAI_IDS_SCAN_WINDOW_SECONDS", "XAI_IDS_CONFIDENCE_THRESHOLD",
    ):
        environment.pop(key, None)
    environment["XAI_IDS_SKIP_CAPABILITY_CHECK"] = "true"
    environment["XAI_IDS_BENIGN_CALIBRATION_REPORT"] = str(baseline_path)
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
    assert "benign baseline: FAILED" in result.stdout
    assert result.stdout.splitlines()[-1] == (
        "DEMO NOT READY: benign baseline is missing or failed"
    )


def test_benign_calibration_uses_live_attack_gates():
    from calibrate_benign import is_guarded_attack

    assert is_guarded_attack(3, 0.70, False, False, False, False)
    assert not is_guarded_attack(0, 0.99, False, False, False, False)
    assert not is_guarded_attack(3, 0.69, False, False, False, False)
    assert not is_guarded_attack(3, 0.99, True, False, False, False)
    assert not is_guarded_attack(3, 0.99, False, True, False, False)
    assert not is_guarded_attack(3, 0.99, False, False, True, False)
    assert not is_guarded_attack(3, 0.99, False, False, False, True)