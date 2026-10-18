import ipaddress
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from dashboard.live_capture import LivePacketCapture, PacketRecord, ScanHeuristic
from dashboard.traffic_safety import flow_is_allowed


def packet(timestamp, source, destination, port=0, protocol=1):
    return PacketRecord(
        timestamp=timestamp,
        length=60,
        payload_length=0,
        src=source,
        dst=destination,
        src_port=40000,
        dst_port=port,
        protocol=protocol,
        header_length=20,
    )


def test_six_distinct_hosts_trigger_host_discovery_rule():
    detector = ScanHeuristic(distinct_hosts=5, window_seconds=2.0)
    alerts = [
        detector.process(packet(index * 0.1, "172.20.10.4", f"172.20.10.{10 + index}"))
        for index in range(6)
    ]

    emitted = [alert for alert in alerts if alert is not None]
    assert len(emitted) == 1
    assert emitted[0]["alert_type"] == "Possible host discovery (rule-based)"
    assert emitted[0]["distinct_count"] == 5
    assert emitted[0]["protocol_mix"] == "ICMP"
    assert "172.20.10.4" in emitted[0]["explanation"]
    assert "2 s" in emitted[0]["explanation"]
    assert "No block recommendation" in emitted[0]["explanation"]


def test_three_distinct_hosts_do_not_trigger():
    detector = ScanHeuristic(distinct_hosts=5, window_seconds=2.0)
    alerts = [
        detector.process(packet(index * 0.1, "172.20.10.4", f"172.20.10.{10 + index}"))
        for index in range(3)
    ]

    assert alerts == [None, None, None]


def test_distinct_ports_on_one_host_trigger_port_scan_rule():
    detector = ScanHeuristic(distinct_hosts=20, distinct_ports=10, window_seconds=2.0)
    alerts = [
        detector.process(
            packet(index * 0.1, "172.20.10.4", "172.20.10.2", 20 + index, protocol=6)
        )
        for index in range(10)
    ]

    emitted = [alert for alert in alerts if alert is not None]
    assert len(emitted) == 1
    assert emitted[0]["alert_type"] == "Possible port scan (rule-based)"
    assert emitted[0]["dest_ip"] == "172.20.10.2"
    assert emitted[0]["distinct_count"] == 10
    assert emitted[0]["protocol_mix"] == "TCP"


def test_only_one_rule_alert_per_source_per_sliding_window():
    detector = ScanHeuristic(distinct_hosts=5, window_seconds=2.0)
    first_alerts = [
        detector.process(packet(index * 0.1, "172.20.10.4", f"172.20.10.{10 + index}"))
        for index in range(6)
    ]
    within_window = [
        detector.process(packet(0.7 + index * 0.1, "172.20.10.4", f"172.20.11.{10 + index}"))
        for index in range(6)
    ]
    after_window = [
        detector.process(packet(2.5 + index * 0.1, "172.20.10.4", f"172.20.12.{10 + index}"))
        for index in range(6)
    ]

    assert sum(alert is not None for alert in first_alerts) == 1
    assert all(alert is None for alert in within_window)
    assert sum(alert is not None for alert in after_window) == 1


@pytest.mark.parametrize("destination", ["224.0.0.251", "169.254.1.8"])
def test_capture_filter_excludes_multicast_and_link_local_from_heuristic(
    destination, monkeypatch
):
    import dashboard.live_capture as capture_module

    monkeypatch.setattr(capture_module, "packet_to_record", lambda record: record)
    capture = LivePacketCapture(
        interface="lo",
        address_filter=lambda source, dest: flow_is_allowed(source, dest),
        scan_distinct_hosts=5,
    )
    for index in range(6):
        capture._on_packet(packet(index * 0.1, "172.20.10.4", destination))

    assert capture.poll_rule_alerts() == []


def test_demo_host_filter_is_respected_before_scan_counting(monkeypatch):
    import dashboard.live_capture as capture_module

    monkeypatch.setattr(capture_module, "packet_to_record", lambda record: record)
    demo_hosts = (ipaddress.ip_network("172.20.10.4/32"),)
    capture = LivePacketCapture(
        interface="lo",
        address_filter=lambda source, dest: flow_is_allowed(
            source, dest, demo_only=True, demo_hosts=demo_hosts
        ),
        scan_distinct_hosts=5,
    )
    for index in range(6):
        capture._on_packet(
            packet(index * 0.1, "172.20.10.4", f"172.20.10.{20 + index}")
        )
    for index in range(6):
        capture._on_packet(
            packet(index * 0.1, "172.20.10.5", f"172.20.11.{20 + index}")
        )

    alerts = capture.poll_rule_alerts()
    assert len(alerts) == 1
    assert alerts[0]["source_ip"] == "172.20.10.4"


def test_dashboard_rule_alert_is_separate_from_model_alert():
    from dashboard.app import make_rule_alert

    alert = make_rule_alert({
        "timestamp": 100.0,
        "source_ip": "172.20.10.4",
        "dest_ip": "multiple hosts",
        "alert_type": "Possible host discovery (rule-based)",
        "explanation": "Observed scan pattern. No block recommendation.",
    })

    assert alert["alert_source"] == "Rule"
    assert alert["traffic_label"] == "Live"
    assert alert["severity"] == "Review"
    assert alert["confidence"] is None
    assert alert["features"] is None
    assert "ood_score" not in alert
    assert "No block recommendation" in alert["llm_summary"]


def test_arp_who_has_sweep_triggers_after_six_distinct_targets():
    from scapy.all import ARP, Ether

    detector = ScanHeuristic(distinct_hosts=5, window_seconds=2.0)
    for index in range(6):
        packet = Ether(src="00:11:22:33:44:55") / ARP(op=1, hwsrc="00:11:22:33:44:55", psrc="172.20.10.4", pdst=f"172.20.10.{10 + index}")
        alert = detector.process_arp_request("172.20.10.4", "00:11:22:33:44:55", f"172.20.10.{10 + index}", 0.1 * index)
        if alert is not None:
            emitted = alert

    assert emitted["alert_type"] == "Possible host discovery (rule-based, ARP sweep)"
    assert emitted["distinct_count"] == 5
    assert emitted["protocol_mix"] == "ARP"
    assert "172.20.10.4" in emitted["explanation"]
    assert "No block recommendation" in emitted["explanation"]


def test_arp_request_replies_and_gratuitous_arp_are_ignored():
    from scapy.all import ARP, Ether

    from dashboard.live_capture import _arp_who_has_request

    request = Ether(src="00:11:22:33:44:55") / ARP(op=1, hwsrc="00:11:22:33:44:55", psrc="172.20.10.4", pdst="172.20.10.20")
    reply = Ether(src="00:11:22:33:44:55") / ARP(op=2, hwsrc="00:11:22:33:44:55", psrc="172.20.10.4", pdst="172.20.10.20")
    gratuitous = Ether(src="00:11:22:33:44:55") / ARP(op=1, hwsrc="00:11:22:33:44:55", psrc="172.20.10.4", pdst="172.20.10.4")

    assert _arp_who_has_request(request) == ("172.20.10.4", "00:11:22:33:44:55", "172.20.10.20", pytest.approx(request.time, rel=1e-6))
    assert _arp_who_has_request(reply) is None
    assert _arp_who_has_request(gratuitous) is None


def test_arp_sweep_uses_lan_allowlist_and_ignores_demo_host_only(monkeypatch):
    import ipaddress
    from scapy.all import ARP, Ether

    import dashboard.live_capture as capture_module

    capture = LivePacketCapture(interface="lo")
    capture.arp_allowlist = (ipaddress.ip_network("192.168.1.0/24"),)
    capture.arp_demo_only = True
    capture.arp_demo_hosts = (ipaddress.ip_network("192.168.1.37/32"),)
    monkeypatch.setattr(
        capture_module,
        "packet_to_record",
        lambda _packet: pytest.fail("ARP must not be handled as an IP flow"),
    )
    for index in range(6):
        packet = (
            Ether(src="00:11:22:33:44:55")
            / ARP(
                op=1,
                hwsrc="00:11:22:33:44:55",
                psrc="192.168.1.8",
                pdst=f"192.168.1.{20 + index}",
            )
        )
        capture._on_packet(packet)

    alerts = capture.poll_rule_alerts()
    assert len(alerts) == 1
    assert alerts[0]["alert_type"] == (
        "Possible host discovery (rule-based, ARP sweep)"
    )
    assert capture.metrics["arp_packets_seen"] == 6


def test_empty_alert_state_messages_and_hidden_withheld_count():
    from dashboard.app import make_empty_alert_message, get_visible_alerts

    alerts = [
        {"label": -1, "class_name": "Unknown / Out-of-distribution"},
        {"label": 1, "confidence": 0.40, "needs_review": True},
    ]
    assert make_empty_alert_message([]) == "No alerts yet. Waiting for traffic..."
    assert get_visible_alerts(alerts) == []
    msg = make_empty_alert_message(alerts)
    assert "2 flows withheld" in msg
