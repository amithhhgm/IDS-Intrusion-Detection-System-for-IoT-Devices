import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.schema import FEATURE_NAMES
from dashboard.traffic_safety import (
    FeatureOODGuard,
    flow_is_allowed,
    is_impossible_network_label,
    parse_demo_hosts,
    parse_iot_device_ips,
    parse_networks,
)


@pytest.mark.parametrize(
    ("source", "destination"),
    [
        ("192.168.1.10", "224.0.0.251"),
        ("169.254.1.10", "192.168.1.10"),
        ("192.168.1.10", "255.255.255.255"),
    ],
)
def test_flow_filter_drops_multicast_link_local_and_broadcast(source, destination):
    assert not flow_is_allowed(source, destination)


def test_flow_filter_drops_configured_directed_broadcast_and_denied_cidr():
    assert not flow_is_allowed(
        "192.168.1.10", "192.168.1.255",
        broadcast_networks=parse_networks("192.168.1.0/24"),
    )
    assert not flow_is_allowed(
        "192.168.1.10", "10.20.30.40",
        denylist=parse_networks("10.20.30.0/24"),
    )


def test_flow_filter_can_drop_public_addresses():
    assert not flow_is_allowed("192.168.1.10", "4.207.44.64", drop_public=True)
    assert flow_is_allowed("192.168.1.10", "4.207.44.64")


def test_demo_host_filter_keeps_configured_host_and_drops_other_flows():
    demo_hosts = parse_networks("172.20.10.4,172.20.10.0/28")
    assert flow_is_allowed(
        "172.20.10.4", "8.8.8.8", demo_only=True, demo_hosts=demo_hosts
    )
    assert not flow_is_allowed(
        "192.168.1.10", "8.8.8.8", demo_only=True, demo_hosts=demo_hosts
    )
    assert not flow_is_allowed(
        "192.168.1.10", "8.8.8.8", demo_only=True, demo_hosts=()
    )


def test_demo_host_filter_allows_monitor_origin_sweep_using_source_match():
    monitor_only = parse_networks("192.168.1.37")

    assert flow_is_allowed(
        "192.168.1.37", "192.168.1.22",
        demo_only=True, demo_hosts=monitor_only,
    )


def test_demo_hosts_accept_individual_ips_and_reject_cidrs():
    assert len(parse_demo_hosts("192.168.1.37,2001:db8::1")) == 2
    with pytest.raises(ValueError):
        parse_demo_hosts("192.168.1.0/24")


def test_iot_device_ips_accept_individual_addresses_and_reject_cidrs_or_invalid_ips():
    assert len(parse_iot_device_ips("192.168.1.37,2001:db8::10")) == 2
    with pytest.raises(ValueError):
        parse_iot_device_ips("192.168.1.0/24")
    with pytest.raises(ValueError):
        parse_iot_device_ips("not-an-ip")


def test_ood_guard_flags_out_of_range_benign_vector_but_accepts_training_row():
    training = np.zeros((100, len(FEATURE_NAMES)), dtype=np.float32)
    training[:, 0] = np.linspace(0.0, 1.0, len(training))
    guard = FeatureOODGuard.fit(training)

    in_range = training[len(training) // 2]
    out_of_range = in_range.copy()
    out_of_range[:20] = 10.0

    assert guard.score(in_range) == 0.0
    assert guard.score(out_of_range) > 0.2
    assert "flow_duration" in guard.out_of_range_features(out_of_range)


def test_arp_spoof_label_is_impossible_for_ip_flow():
    assert is_impossible_network_label(31, is_ip_flow=True)
    assert not is_impossible_network_label(31, is_ip_flow=False)
    assert not is_impossible_network_label(23, is_ip_flow=True)


def test_web_attack_without_tcp_web_or_ssh_service_is_impossible():
    assert is_impossible_network_label(
        29, is_ip_flow=True, protocol=17, src_port=40000, dst_port=53
    )
    assert is_impossible_network_label(
        26, is_ip_flow=True, protocol=6, src_port=40000, dst_port=9000
    )
    assert is_impossible_network_label(
        29, is_ip_flow=True, protocol=6, src_port=40000, dst_port=21
    )
    assert not is_impossible_network_label(
        29, is_ip_flow=True, protocol=6, src_port=40000, dst_port=22
    )


def test_dos_family_requires_live_packet_rate_floor():
    assert is_impossible_network_label(
        10, is_ip_flow=True, protocol=17, packet_rate=9.99
    )
    assert is_impossible_network_label(
        10, is_ip_flow=True, protocol=17, packet_rate=None
    )
    assert not is_impossible_network_label(
        10, is_ip_flow=True, protocol=17, packet_rate=10.0
    )


def test_mirai_class_requires_an_iot_service_port_on_live_flow():
    assert is_impossible_network_label(
        19, is_ip_flow=True, protocol=6, src_port=40000, dst_port=443
    )
    assert not is_impossible_network_label(
        19, is_ip_flow=True, protocol=6, src_port=40000, dst_port=23
    )
    assert not is_impossible_network_label(
        19, is_ip_flow=False, protocol=None
    )


def test_live_ood_alert_skips_classifier_and_block_recommendation():
    from dashboard.app import enrich_alert

    class MustNotClassify:
        def predict_single(self, features):
            raise AssertionError("OOD feature vector reached classification")

    guard = FeatureOODGuard.fit(np.zeros((100, len(FEATURE_NAMES))))
    alert = {
        "features": np.ones(len(FEATURE_NAMES), dtype=np.float32),
        "source_ip": "192.168.1.10",
        "live_capture": True,
    }

    result = enrich_alert(
        alert, MustNotClassify(), None, None, None,
        scale_features=True, ood_guard=guard, ood_threshold=0.1,
    )

    assert result["label"] == -1
    assert result["class_name"] == "Unknown / Out-of-distribution"
    assert result["severity"] == "Info"
    assert result["ood_score"] == 1.0
    assert "no block recommendation" in result["llm_summary"]


def test_confident_arp_prediction_for_ip_flow_becomes_needs_review():
    from dashboard.app import enrich_alert

    class PredictARP:
        def predict_single(self, features):
            return 31, 0.984, np.array([0.016, 0.984])

    alert = {
        "features": np.zeros(len(FEATURE_NAMES), dtype=np.float32),
        "source_ip": "172.20.10.4",
        "dest_ip": "4.207.44.64",
        "live_capture": True,
    }

    result = enrich_alert(alert, PredictARP(), None, None, None)

    assert result["class_name"] == "Needs review"
    assert result["severity"] == "Review"
    assert result["needs_review"] is True
    assert result["impossible_label"] is True
    assert "no block recommendation" in result["llm_summary"]