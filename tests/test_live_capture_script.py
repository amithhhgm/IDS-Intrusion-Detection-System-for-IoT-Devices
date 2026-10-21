import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_live_capture.sh"


def test_live_capture_script_uses_venv_python():
    env = os.environ.copy()
    env["INTERFACE"] = "lo"
    env["XAI_IDS_MONITOR_IP"] = "127.0.0.1"
    env["XAI_IDS_ATTACKER_IPS"] = ""
    env["XAI_IDS_DEMO_HOSTS"] = "127.0.0.1"
    env["XAI_IDS_DEMO_HOSTS_ONLY"] = "true"
    env["XAI_IDS_SKIP_CAPABILITY_CHECK"] = "true"

    result = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Interpreter used:" in result.stdout
    assert "/venv/bin/python" in result.stdout
    assert "ERROR: Scapy is unavailable" not in result.stdout
    assert "ERROR: Demo hosts only is enabled" not in result.stdout
    assert "Network: 127.0.0.0/8" in result.stdout
    assert "Protected target IPs: 127.0.0.1" in result.stdout
    assert "This preflight does not initiate scans." in result.stdout
    assert "sudo nmap" not in result.stdout


def test_live_capture_preflight_fails_with_one_line_on_monitor_ip_mismatch():
    env = os.environ.copy()
    env["INTERFACE"] = "lo"
    env["XAI_IDS_MONITOR_IP"] = "192.0.2.99"
    env["XAI_IDS_SKIP_CAPABILITY_CHECK"] = "true"

    result = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert result.stdout == ""
    assert result.stderr.splitlines() == [
        "ERROR: configured monitor IP does not match the IPv4 address on capture interface lo."
    ]


def test_live_capture_script_requires_demo_hosts_when_demo_only_requested():
    env = os.environ.copy()
    env["INTERFACE"] = "lo"
    env["XAI_IDS_MONITOR_IP"] = "127.0.0.1"
    env["XAI_IDS_ATTACKER_IPS"] = "127.0.0.2"
    env["XAI_IDS_DEMO_HOSTS"] = ""
    env["XAI_IDS_DEMO_HOSTS_ONLY"] = "true"
    env["XAI_IDS_SKIP_CAPABILITY_CHECK"] = "true"

    result = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Protected target IPs: 127.0.0.1" in result.stdout


def test_live_capture_defaults_are_read_from_env(monkeypatch):
    import importlib
    import config

    monkeypatch.setenv("XAI_IDS_LIVE_CAPTURE_MODE", "true")
    monkeypatch.setenv("XAI_IDS_DEMO_HOSTS_ONLY", "true")
    monkeypatch.setenv("XAI_IDS_DROP_PUBLIC", "true")
    importlib.reload(config)
    assert config.LIVE_CAPTURE_MODE is True
    assert config.LIVE_DEMO_HOSTS_ONLY is True
    assert config.LIVE_CAPTURE_DROP_PUBLIC is True

    monkeypatch.delenv("XAI_IDS_LIVE_CAPTURE_MODE", raising=False)
    monkeypatch.delenv("XAI_IDS_DEMO_HOSTS_ONLY", raising=False)
    monkeypatch.delenv("XAI_IDS_DROP_PUBLIC", raising=False)
    importlib.reload(config)


def test_live_capture_script_rejects_cidr_demo_hosts():
    env = os.environ.copy()
    env["INTERFACE"] = "lo"
    env["XAI_IDS_MONITOR_IP"] = "127.0.0.1"
    env["XAI_IDS_ATTACKER_IPS"] = ""
    env["XAI_IDS_DEMO_HOSTS"] = "127.0.0.1,127.0.0.0/8"
    env["XAI_IDS_DEMO_HOSTS_ONLY"] = "true"
    env["XAI_IDS_SKIP_CAPABILITY_CHECK"] = "true"

    result = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "single IP addresses, not CIDRs" in result.stderr


def test_live_capture_script_rejects_cidr_iot_device_ips():
    env = os.environ.copy()
    env["INTERFACE"] = "lo"
    env["XAI_IDS_MONITOR_IP"] = "127.0.0.1"
    env["XAI_IDS_IOT_DEVICE_IPS"] = "127.0.0.0/8"
    env["XAI_IDS_DEMO_HOSTS_ONLY"] = "true"
    env["XAI_IDS_SKIP_CAPABILITY_CHECK"] = "true"

    result = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "IoT target values must be single IP addresses, not CIDRs" in result.stderr


def test_live_capture_script_loads_dotenv_safely_with_environment_precedence(tmp_path):
    project = tmp_path / "project"
    scripts_dir = project / "scripts"
    python_dir = project / "venv" / "bin"
    scripts_dir.mkdir(parents=True)
    python_dir.mkdir(parents=True)
    shutil.copyfile(SCRIPT, scripts_dir / SCRIPT.name)
    (python_dir / "python").symlink_to(sys.executable)
    marker = tmp_path / "preflight-env-code-ran"
    (project / ".env").write_text(
        "XAI_IDS_DASHBOARD_PASSWORD_HASH=fake-secret-sentinel\n"
        "XAI_IDS_CAPTURE_INTERFACE=lo\n"
        "XAI_IDS_MONITOR_IP=127.0.0.1\n"
        "XAI_IDS_CAPTURE_ALLOWLIST=file-allowlist\n"
        "XAI_IDS_DEMO_HOSTS=127.0.0.1,127.0.0.0/8\n"
        "XAI_IDS_ATTACKER_IPS=\n"
        "XAI_IDS_DEMO_HOSTS_ONLY=true\n"
        "XAI_IDS_LIVE_CAPTURE_MODE=true\n"
        "XAI_IDS_DROP_PUBLIC=true\n"
        "XAI_IDS_OOD_THRESHOLD=0.44\n"
        "XAI_IDS_SOURCE_IP_WINDOWS=true\n"
        "XAI_IDS_SOURCE_WINDOW_PACKETS=17\n"
        "XAI_IDS_SOURCE_WINDOW_SECONDS=3.25\n"
        "XAI_IDS_SCAN_DISTINCT_HOSTS=7\n"
        "XAI_IDS_SCAN_DISTINCT_PORTS=13\n"
        "XAI_IDS_SCAN_WINDOW_SECONDS=4.5\n"
        f"XAI_IDS_CAPTURE_BPF=$(touch {marker})\n"
    )
    environment = os.environ.copy()
    for key in (
        "INTERFACE", "XAI_IDS_PYTHON", "XAI_IDS_DASHBOARD_PASSWORD_HASH",
        "XAI_IDS_CAPTURE_INTERFACE", "XAI_IDS_MONITOR_IP",
        "XAI_IDS_CAPTURE_ALLOWLIST", "XAI_IDS_DEMO_HOSTS",
        "XAI_IDS_ATTACKER_IPS", "XAI_IDS_DEMO_HOSTS_ONLY",
        "XAI_IDS_LIVE_CAPTURE_MODE", "XAI_IDS_DROP_PUBLIC",
        "XAI_IDS_OOD_THRESHOLD", "XAI_IDS_SOURCE_IP_WINDOWS",
        "XAI_IDS_SOURCE_WINDOW_PACKETS", "XAI_IDS_SOURCE_WINDOW_SECONDS",
        "XAI_IDS_SCAN_DISTINCT_HOSTS", "XAI_IDS_SCAN_DISTINCT_PORTS",
        "XAI_IDS_SCAN_WINDOW_SECONDS", "XAI_IDS_CAPTURE_BPF",
    ):
        environment.pop(key, None)
    environment.update({
        "XAI_IDS_SKIP_CAPABILITY_CHECK": "true",
        "XAI_IDS_CAPTURE_ALLOWLIST": "environment-allowlist",
        "XAI_IDS_OOD_THRESHOLD": "0.77",
        "XAI_IDS_SCAN_DISTINCT_PORTS": "99",
    })

    result = subprocess.run(
        ["bash", str(scripts_dir / SCRIPT.name)],
        cwd=project,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "Interface: lo" in result.stdout
    assert "Monitor IP: 127.0.0.1" in result.stdout
    assert "Capture allowlist: environment-allowlist" in result.stdout
    assert "OOD threshold: 0.77" in result.stdout
    assert "Source-IP window enabled: true" in result.stdout
    assert "Source-IP window packets: 17" in result.stdout
    assert "Source-IP window seconds: 3.25" in result.stdout
    assert "Scan heuristic distinct hosts: 7" in result.stdout
    assert "Scan heuristic distinct ports: 99" in result.stdout
    assert "Scan heuristic window seconds: 4.5" in result.stdout
    assert "Live capture mode: true" in result.stdout
    assert "Demo hosts only: true" in result.stdout
    assert "single IP addresses, not CIDRs" in result.stderr
    assert "fake-secret-sentinel" not in result.stdout + result.stderr
    assert not marker.exists()


def test_revoke_capture_script_only_prints_removal_command(tmp_path):
    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    fake_getcap = mock_bin / "getcap"
    fake_getcap.write_text(
        '#!/usr/bin/env bash\nprintf "%s cap_net_raw=ep\\n" "$FAKE_CAP_PATH"\n'
    )
    fake_getcap.chmod(0o755)
    fake_sudo = mock_bin / "sudo"
    marker = tmp_path / "sudo-was-run"
    fake_sudo.write_text(f'#!/usr/bin/env bash\nprintf called > "{marker}"\n')
    fake_sudo.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{mock_bin}:{env['PATH']}"
    env["FAKE_CAP_PATH"] = str(ROOT / "venv" / "bin" / "python")
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "revoke_capture.sh")],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    resolved = subprocess.check_output(
        ["readlink", "-f", env["FAKE_CAP_PATH"]], text=True
    ).strip()
    assert result.returncode == 0
    assert result.stdout == f"sudo setcap -r {resolved}\n"
    assert not marker.exists()
