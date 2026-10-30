import ipaddress
import sys
from types import SimpleNamespace

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def fake_runner_factory(address="172.20.10.5/28", gateway="172.20.10.1",
                        neighbors=("172.20.10.1", "172.20.10.4", "172.20.10.8")):
    def run(command, **kwargs):
        if command[:4] == ["ip", "-4", "-o", "addr"]:
            return SimpleNamespace(stdout=f"2: wlp8s0    inet {address} scope global\n")
        if command[:4] == ["ip", "route", "show", "default"]:
            return SimpleNamespace(stdout=f"default via {gateway} dev wlp8s0\n")
        if command[:4] == ["ip", "neigh", "show", "dev"]:
            return SimpleNamespace(
                stdout="\n".join(f"{item} dev wlp8s0 REACHABLE" for item in neighbors)
            )
        raise AssertionError(command)
    return run


def test_empty_network_config_uses_detected_values_and_excludes_gateway():
    from dashboard.network_config import resolve_network

    result = resolve_network(
        "wlp8s0",
        configured_monitor_ip="",
        configured_allowlist="",
        demo_hosts="",
        attacker_ips="",
        runner=fake_runner_factory(),
    )

    assert result.monitor_ip == "172.20.10.5"
    assert result.allowlist == (ipaddress.ip_network("172.20.10.0/28"),)
    assert result.demo_hosts == (ipaddress.ip_network("172.20.10.5/32"),)
    assert result.gateway_ip == "172.20.10.1"
    assert result.neighbors == ("172.20.10.4", "172.20.10.8")
    assert result.warnings == ()


def test_stale_network_config_warns_and_uses_detected_values():
    from dashboard.network_config import resolve_network

    result = resolve_network(
        "wlp8s0",
        configured_monitor_ip="10.37.0.71",
        configured_allowlist="10.37.0.0/24",
        runner=fake_runner_factory(),
    )

    assert result.monitor_ip == "172.20.10.5"
    assert result.allowlist == (ipaddress.ip_network("172.20.10.0/28"),)
    assert any("XAI_IDS_MONITOR_IP=10.37.0.71" in warning for warning in result.warnings)
    assert any("XAI_IDS_CAPTURE_ALLOWLIST=10.37.0.0/24" in warning for warning in result.warnings)


def test_gateway_is_removed_from_attacker_candidates():
    from dashboard.network_config import resolve_network

    result = resolve_network(
        "wlp8s0",
        attacker_ips="172.20.10.1,172.20.10.8",
        runner=fake_runner_factory(),
    )

    assert result.attacker_ips == ("172.20.10.8",)
