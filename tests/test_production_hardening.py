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
