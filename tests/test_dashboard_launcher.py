import hashlib
import os
import pty
import select
import secrets
import shutil
import subprocess
import time
from pathlib import Path


def _make_isolated_project(tmp_path):
    repo_root = Path(__file__).parent.parent
    project = tmp_path / "project"
    scripts_dir = project / "scripts"
    streamlit_dir = project / "venv" / "bin"
    scripts_dir.mkdir(parents=True)
    streamlit_dir.mkdir(parents=True)
    shutil.copyfile(repo_root / "scripts" / "run_dashboard.sh", scripts_dir / "run_dashboard.sh")
    streamlit = streamlit_dir / "streamlit"
    streamlit.write_text(
        '''#!/usr/bin/env bash
case "${XAI_IDS_DASHBOARD_PASSWORD_HASH:-}" in
  aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa) printf 'source=environment\\n' ;;
  bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb) printf 'source=file\\n' ;;
  *) printf 'source=missing\\n' ;;
esac
if [[ "${FAKE_PRINT_LIVE_ENV:-}" == true ]]; then
  printf 'live=%s\\ndemo_only=%s\\ndrop_public=%s\\ncapture_allowlist=%s\\ndemo_hosts=%s\\nOOD=%s\\npromiscuous=%s\\nsource_windows=%s\\nsource_packets=%s\\nsource_seconds=%s\\nscan_hosts=%s\\nscan_ports=%s\\nscan_window=%s\\nalert_rate=%s\\nalert_window=%s\\ncapture_stall=%s\\ndenylist=%s\\n' \\
    "${XAI_IDS_LIVE_CAPTURE_MODE:-unset}" "${XAI_IDS_DEMO_HOSTS_ONLY:-unset}" \\
    "${XAI_IDS_DROP_PUBLIC:-unset}" "${XAI_IDS_CAPTURE_ALLOWLIST:-unset}" \\
    "${XAI_IDS_DEMO_HOSTS:-unset}" "${XAI_IDS_OOD_THRESHOLD:-unset}" \\
    "${XAI_IDS_CAPTURE_PROMISCUOUS:-unset}" \\
    "${XAI_IDS_SOURCE_IP_WINDOWS:-unset}" "${XAI_IDS_SOURCE_WINDOW_PACKETS:-unset}" \\
    "${XAI_IDS_SOURCE_WINDOW_SECONDS:-unset}" "${XAI_IDS_SCAN_DISTINCT_HOSTS:-unset}" \\
    "${XAI_IDS_SCAN_DISTINCT_PORTS:-unset}" "${XAI_IDS_SCAN_WINDOW_SECONDS:-unset}" \\
    "${XAI_IDS_SOURCE_ALERT_RATE_LIMIT:-unset}" "${XAI_IDS_SOURCE_ALERT_WINDOW_SECONDS:-unset}" \\
    "${XAI_IDS_CAPTURE_STALL_SECONDS:-unset}" \\
    "${XAI_IDS_CAPTURE_DENYLIST:-unset}"
fi
'''
    )
    streamlit.chmod(0o755)
    return project, scripts_dir / "run_dashboard.sh"


def _run_password_reset(project, launcher, first_entry, second_entry, inherited_hash=None):
    master_fd, slave_fd = pty.openpty()
    environment = os.environ.copy()
    environment.pop("XAI_IDS_DASHBOARD_PASSWORD_HASH", None)
    if inherited_hash is not None:
        environment["XAI_IDS_DASHBOARD_PASSWORD_HASH"] = inherited_hash
    process = subprocess.Popen(
        ["bash", str(launcher), "--reset-password"],
        cwd=project,
        stdin=slave_fd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=environment,
    )
    os.close(slave_fd)
    output = bytearray()

    def answer_prompt(prompt, value):
        deadline = time.monotonic() + 3
        while prompt not in output:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([process.stdout], [], [], remaining)[0]:
                process.kill()
                raise AssertionError("Password reset prompt was not shown")
            output.extend(os.read(process.stdout.fileno(), 1024))
        os.write(master_fd, value.encode("utf-8") + b"\n")

    try:
        answer_prompt(b"New dashboard password: ", first_entry)
        answer_prompt(b"Confirm dashboard password: ", second_entry)
        remainder, _ = process.communicate(timeout=3)
        output.extend(remainder)
        return process.returncode, bytes(output)
    finally:
        os.close(master_fd)


def test_launcher_fails_fast_without_hash_on_noninteractive_stdin(tmp_path):
    isolated_root, launcher = _make_isolated_project(tmp_path)

    environment = os.environ.copy()
    environment.pop("XAI_IDS_DASHBOARD_PASSWORD_HASH", None)
    result = subprocess.run(
        ["bash", str(launcher)],
        cwd=isolated_root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=2,
        env=environment,
        check=False,
    )

    assert result.returncode == 1
    assert "Dashboard authentication is not configured" in result.stderr
    assert "XAI_IDS_DASHBOARD_PASSWORD_HASH" in result.stderr
    assert "password" not in result.stdout.lower()


def test_dashboard_startup_rejects_missing_malformed_and_weak_password_hashes():
    import pytest

    from dashboard.app import validate_dashboard_password_configuration

    for configured_hash in (
        None,
        "not-a-sha256-hash",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ):
        with pytest.raises(ValueError):
            validate_dashboard_password_configuration(configured_hash)

    validate_dashboard_password_configuration("f" * 64)


def test_launcher_prefers_environment_hash_to_env_file(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)
    (project / ".env").write_text(
        "XAI_IDS_DASHBOARD_PASSWORD_HASH="
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n"
    )
    environment = os.environ.copy()
    environment["XAI_IDS_DASHBOARD_PASSWORD_HASH"] = "a" * 64

    result = subprocess.run(
        ["bash", str(launcher)],
        cwd=project,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=2,
        env=environment,
        check=False,
    )

    assert result.returncode == 0
    assert result.stdout == "source=environment\n"


def test_launcher_reads_env_file_without_prompting(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)
    (project / ".env").write_text(
        'export XAI_IDS_DASHBOARD_PASSWORD_HASH="'
        + "b" * 64 + '"\n'
    )
    environment = os.environ.copy()
    environment.pop("XAI_IDS_DASHBOARD_PASSWORD_HASH", None)

    result = subprocess.run(
        ["bash", str(launcher)],
        cwd=project,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=2,
        env=environment,
        check=False,
    )

    assert result.returncode == 0
    assert result.stdout == "source=file\n"
    assert "Readiness check: scripts/demo_ready.sh" in result.stderr


def test_launcher_loads_live_settings_safely_with_environment_precedence(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)
    marker = tmp_path / "env-code-ran"
    (project / ".env").write_text(
        "XAI_IDS_DASHBOARD_PASSWORD_HASH=" + "b" * 64 + "\n"
        "XAI_IDS_LIVE_CAPTURE_MODE=true\n"
        "XAI_IDS_DEMO_HOSTS_ONLY=true\n"
        "XAI_IDS_DROP_PUBLIC=true\n"
        "XAI_IDS_CAPTURE_PROMISCUOUS=false\n"
        "XAI_IDS_CAPTURE_ALLOWLIST=file-allowlist\n"
        "XAI_IDS_DEMO_HOSTS=file-demo\n"
        '  export XAI_IDS_OOD_THRESHOLD = "0.44"\n'
        "XAI_IDS_SOURCE_IP_WINDOWS=true\n"
        "XAI_IDS_SOURCE_WINDOW_PACKETS=17\n"
        "XAI_IDS_SOURCE_WINDOW_SECONDS=3.25\n"
        "XAI_IDS_SCAN_DISTINCT_HOSTS=7\n"
        "XAI_IDS_SCAN_DISTINCT_PORTS=13\n"
        "XAI_IDS_SCAN_WINDOW_SECONDS=4.5\n"
        "XAI_IDS_SOURCE_ALERT_RATE_LIMIT=9\n"
        "XAI_IDS_SOURCE_ALERT_WINDOW_SECONDS=25.0\n"
        "XAI_IDS_CAPTURE_STALL_SECONDS=45\n"
        f"XAI_IDS_CAPTURE_DENYLIST=$(touch {marker})\n"
    )
    environment = os.environ.copy()
    for key in (
        "XAI_IDS_DASHBOARD_PASSWORD_HASH", "XAI_IDS_LIVE_CAPTURE_MODE",
        "XAI_IDS_DEMO_HOSTS_ONLY", "XAI_IDS_DROP_PUBLIC",
        "XAI_IDS_CAPTURE_PROMISCUOUS",
        "XAI_IDS_CAPTURE_ALLOWLIST", "XAI_IDS_DEMO_HOSTS",
        "XAI_IDS_OOD_THRESHOLD", "XAI_IDS_SOURCE_IP_WINDOWS",
        "XAI_IDS_SOURCE_WINDOW_PACKETS", "XAI_IDS_SOURCE_WINDOW_SECONDS",
        "XAI_IDS_SCAN_DISTINCT_HOSTS", "XAI_IDS_SCAN_DISTINCT_PORTS",
        "XAI_IDS_SCAN_WINDOW_SECONDS", "XAI_IDS_SOURCE_ALERT_RATE_LIMIT",
        "XAI_IDS_SOURCE_ALERT_WINDOW_SECONDS", "XAI_IDS_CAPTURE_STALL_SECONDS",
        "XAI_IDS_CAPTURE_DENYLIST",
    ):
        environment.pop(key, None)
    environment.update({
        "FAKE_PRINT_LIVE_ENV": "true",
        "XAI_IDS_CAPTURE_ALLOWLIST": "environment-allowlist",
        "XAI_IDS_DEMO_HOSTS": "environment-demo",
        "XAI_IDS_SCAN_DISTINCT_PORTS": "99",
    })

    result = subprocess.run(
        ["bash", str(launcher)],
        cwd=project,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=2,
        env=environment,
        check=False,
    )

    assert result.returncode == 0
    assert result.stdout.splitlines() == [
        "source=file",
        "live=true",
        "demo_only=true",
        "drop_public=true",
        "capture_allowlist=environment-allowlist",
        "demo_hosts=environment-demo",
        "OOD=0.44",
        "promiscuous=false",
        "source_windows=true",
        "source_packets=17",
        "source_seconds=3.25",
        "scan_hosts=7",
        "scan_ports=99",
        "scan_window=4.5",
        "alert_rate=9",
        "alert_window=25.0",
        "capture_stall=45",
        f"denylist=$(touch {marker})",
    ]
    assert not marker.exists()
    assert "b" * 64 not in result.stdout + result.stderr


def test_legacy_setcap_option_is_rejected(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)
    environment = os.environ.copy()
    environment.pop("XAI_IDS_DASHBOARD_PASSWORD_HASH", None)

    result = subprocess.run(
        ["bash", str(launcher), "--setcap"],
        cwd=project,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=2,
        env=environment,
        check=False,
    )

    assert result.returncode == 2
    assert result.stdout == ""
    assert "--reset-password" in result.stderr
    assert "sudo setcap" not in result.stdout + result.stderr


def test_noninteractive_password_reset_fails_fast_without_changing_env(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)
    env_file = project / ".env"
    original = b"KEEP_THIS=value\nXAI_IDS_DASHBOARD_PASSWORD_HASH=old-digest\n"
    env_file.write_bytes(original)
    environment = os.environ.copy()
    environment.pop("XAI_IDS_DASHBOARD_PASSWORD_HASH", None)

    result = subprocess.run(
        ["bash", str(launcher), "--reset-password"],
        cwd=project,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=2,
        env=environment,
        check=False,
    )

    assert result.returncode == 1
    assert "requires an interactive terminal" in result.stderr
    assert env_file.read_bytes() == original


def test_password_reset_replaces_env_hash_and_keeps_other_lines(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)
    env_file = project / ".env"
    env_file.write_text(
        "FIRST=value\n"
        "XAI_IDS_DASHBOARD_PASSWORD_HASH=old-one\n"
        "export XAI_IDS_DASHBOARD_PASSWORD_HASH = old-two\n"
        "LAST=value\n"
    )
    password = secrets.token_urlsafe(24)

    returncode, output = _run_password_reset(project, launcher, password, password)

    content = env_file.read_text()
    assignments = [
        line for line in content.splitlines()
        if "XAI_IDS_DASHBOARD_PASSWORD_HASH" in line
    ]
    assert returncode == 0
    assert content.startswith("FIRST=value\nLAST=value\n")
    assert len(assignments) == 1
    assert assignments[0].startswith("XAI_IDS_DASHBOARD_PASSWORD_HASH=")
    password_hash = hashlib.sha256(password.encode("utf-8")).hexdigest()
    assert assignments[0].endswith(password_hash)
    assert password not in content
    assert password.encode("utf-8") not in output
    assert password_hash.encode("ascii") not in output
    assert env_file.stat().st_mode & 0o777 == 0o600


def test_mismatched_password_confirmation_does_not_change_env(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)
    env_file = project / ".env"
    original = b"KEEP_THIS=value\nXAI_IDS_DASHBOARD_PASSWORD_HASH=old-digest\n"
    env_file.write_bytes(original)
    first = secrets.token_urlsafe(24)
    second = secrets.token_urlsafe(24)

    returncode, output = _run_password_reset(project, launcher, first, second)

    assert returncode == 1
    assert b"Passwords do not match" in output
    assert first.encode("utf-8") not in output
    assert second.encode("utf-8") not in output
    assert env_file.read_bytes() == original


def test_password_reset_warns_about_exported_hash_override(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)
    (project / ".env").write_text("KEEP=value\n")
    password = secrets.token_urlsafe(24)

    returncode, output = _run_password_reset(
        project, launcher, password, password, inherited_hash="old-environment-hash"
    )

    assert returncode == 0
    assert b"XAI_IDS_DASHBOARD_PASSWORD_HASH overrides .env" in output
    assert b"unset XAI_IDS_DASHBOARD_PASSWORD_HASH" in output
    assert password.encode("utf-8") not in output


def test_password_reset_rejects_short_password_without_changing_env(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)
    env_file = project / ".env"
    original = b"KEEP=value\n"
    env_file.write_bytes(original)

    returncode, output = _run_password_reset(project, launcher, "short", "short")

    assert returncode == 1
    assert b"at least 12 characters" in output
    assert b"short" not in output
    assert env_file.read_bytes() == original


def test_launcher_rejects_weak_default_hash_without_echoing_it(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)
    weak_hash = hashlib.sha256(b"password").hexdigest()
    environment = os.environ.copy()
    environment["XAI_IDS_DASHBOARD_PASSWORD_HASH"] = weak_hash

    result = subprocess.run(
        ["bash", str(launcher)],
        cwd=project,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=2,
        env=environment,
        check=False,
    )

    assert result.returncode == 1
    assert "weak or default" in result.stderr
    assert weak_hash not in result.stdout + result.stderr
