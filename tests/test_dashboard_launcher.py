import os
import shutil
import subprocess
from pathlib import Path


def _make_isolated_project(tmp_path):
    repo_root = Path(__file__).parent.parent
    project = tmp_path / "project"
    scripts_dir = project / "scripts"
    streamlit_dir = project / "venv" / "bin"
    scripts_dir.mkdir(parents=True)
    streamlit_dir.mkdir(parents=True)
    shutil.copyfile(
        repo_root / "scripts" / "run_dashboard.sh",
        scripts_dir / "run_dashboard.sh",
    )
    streamlit = streamlit_dir / "streamlit"
    streamlit.write_text(
        '''#!/usr/bin/env bash
if [[ -n "${XAI_IDS_DASHBOARD_PASSWORD_HASH:-}" ]]; then
  printf 'legacy_dashboard_hash=present\\n'
else
  printf 'legacy_dashboard_hash=unset\\n'
fi
printf 'capture_interface=%s\\n' "${XAI_IDS_CAPTURE_INTERFACE:-unset}"
'''
    )
    streamlit.chmod(0o755)
    return project, scripts_dir / "run_dashboard.sh"


def test_launcher_starts_without_password_and_does_not_forward_legacy_hash(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)
    environment = os.environ.copy()
    environment["XAI_IDS_DASHBOARD_PASSWORD_HASH"] = "fake-test-only-value"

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
        "legacy_dashboard_hash=unset",
        "capture_interface=unset",
    ]
    assert "fake-test-only-value" not in result.stdout + result.stderr
    assert "Dashboard login is disabled" in result.stderr


def test_launcher_loads_allowed_env_settings_without_evaluating_shell(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)
    marker = tmp_path / "env-code-ran"
    (project / ".env").write_text(
        "XAI_IDS_CAPTURE_INTERFACE=file0\n"
        f"XAI_IDS_CAPTURE_DENYLIST=$(touch {marker})\n"
    )
    environment = os.environ.copy()
    environment.pop("XAI_IDS_CAPTURE_INTERFACE", None)
    environment["XAI_IDS_CAPTURE_ALLOWLIST"] = "environment-allowlist"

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
    assert "capture_interface=file0" in result.stdout
    assert not marker.exists()


def test_launcher_preserves_environment_precedence_for_capture_settings(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)
    (project / ".env").write_text("XAI_IDS_CAPTURE_INTERFACE=file0\n")
    environment = os.environ.copy()
    environment["XAI_IDS_CAPTURE_INTERFACE"] = "environment0"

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
    assert "capture_interface=environment0" in result.stdout


def test_launcher_rejects_removed_password_reset_option(tmp_path):
    project, launcher = _make_isolated_project(tmp_path)

    result = subprocess.run(
        ["bash", str(launcher), "--reset-password"],
        cwd=project,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=2,
        env=os.environ.copy(),
        check=False,
    )

    assert result.returncode == 2
    assert result.stdout == ""
    assert f"Usage: {launcher}" in result.stderr
