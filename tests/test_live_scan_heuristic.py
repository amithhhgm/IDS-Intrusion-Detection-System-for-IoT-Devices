import ipaddress
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from dashboard.live_capture import LivePacketCapture, PacketRecord, ScanHeuristic
from dashboard.traffic_safety import flow_is_allowed

LAN_ALLOWLIST = (ipaddress.ip_network("172.20.0.0/16"),)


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
        flags={"syn"} if protocol == 6 else set(),
    )


def test_six_distinct_hosts_trigger_host_discovery_rule():
    detector = ScanHeuristic(
        distinct_hosts=5, window_seconds=2.0, allowed_networks=LAN_ALLOWLIST
    )
    alerts = [
        detector.process(packet(index * 0.1, "172.20.10.4", f"172.20.10.{10 + index}"))
        for index in range(6)
    ]

    emitted = [alert for alert in alerts if alert is not None]
    assert len(emitted) == 1
    assert emitted[0]["alert_type"] == "Possible host discovery (rule-based)"
    assert emitted[0]["distinct_count"] == 5
    assert emitted[0]["target_ips"] == [
        "172.20.10.10", "172.20.10.11", "172.20.10.12",
        "172.20.10.13", "172.20.10.14",
    ]
    assert "Counted targets:" in emitted[0]["explanation"]
    assert emitted[0]["protocol_mix"] == "ICMP"
    assert "172.20.10.4" in emitted[0]["explanation"]
    assert "2 s" in emitted[0]["explanation"]
    assert "No block recommendation" in emitted[0]["explanation"]


def test_three_distinct_hosts_do_not_trigger():
    detector = ScanHeuristic(
        distinct_hosts=5, window_seconds=2.0, allowed_networks=LAN_ALLOWLIST
    )
    alerts = [
        detector.process(packet(index * 0.1, "172.20.10.4", f"172.20.10.{10 + index}"))
        for index in range(3)
    ]

    assert alerts == [None, None, None]


def test_distinct_ports_on_one_host_trigger_port_scan_rule():
    detector = ScanHeuristic(
        distinct_hosts=20, distinct_ports=10, window_seconds=2.0,
        allowed_networks=LAN_ALLOWLIST,
    )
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


@pytest.mark.parametrize("protocol", [6, 17])
def test_protected_iot_port_scan_triggers_for_tcp_or_udp(protocol):
    detector = ScanHeuristic(
        distinct_hosts=20,
        distinct_ports=10,
        window_seconds=2.0,
        allowed_networks=LAN_ALLOWLIST,
        protected_hosts=(ipaddress.ip_network("172.20.10.2/32"),),
    )
    emitted = None
    for index in range(10):
        emitted = detector.process(
            packet(
                index * 0.1,
                "172.20.10.4",
                "172.20.10.2",
                1000 + index,
                protocol=protocol,
            )
        ) or emitted

    assert emitted is not None
    assert emitted["alert_type"] == "Possible port scan (rule-based)"
    assert emitted["dest_ip"] == "172.20.10.2"
    assert emitted["protected_target_ip"] == "172.20.10.2"
    assert "target: 172.20.10.2" in emitted["explanation"]


def test_port_scan_for_non_protected_lan_host_does_not_trigger():
    detector = ScanHeuristic(
        distinct_hosts=20,
        distinct_ports=10,
        allowed_networks=LAN_ALLOWLIST,
        protected_hosts=(ipaddress.ip_network("172.20.10.2/32"),),
    )
    alerts = [
        detector.process(
            packet(index * 0.1, "172.20.10.4", "172.20.10.3", 1000 + index, 17)
        )
        for index in range(10)
    ]

    assert alerts == [None] * 10


def test_port_scan_targets_any_of_multiple_iot_devices():
    detector = ScanHeuristic(
        distinct_hosts=20,
        distinct_ports=10,
        allowed_networks=LAN_ALLOWLIST,
        protected_hosts=(
            ipaddress.ip_network("172.20.10.2/32"),
            ipaddress.ip_network("172.20.10.5/32"),
        ),
    )
    emitted = None
    for index in range(10):
        emitted = detector.process(
            packet(
                index * 0.1,
                "172.20.10.4",
                "172.20.10.5",
                2000 + index,
                17,
            )
        ) or emitted

    assert emitted is not None
    assert emitted["protected_target_ip"] == "172.20.10.5"


def _capture_for_port_flag_tests(**kwargs):
    return LivePacketCapture(
        interface="lo",
        scan_distinct_hosts=20,
        scan_distinct_ports=10,
        scan_window_seconds=2.0,
        scan_allowlist=LAN_ALLOWLIST,
        protected_targets=("172.20.10.2",),
        local_addresses=("172.20.10.2",),
        **kwargs,
    )


def test_udp_replies_to_recent_monitor_queries_do_not_count_as_port_probes():
    from scapy.all import Ether, IP, UDP

    capture = _capture_for_port_flag_tests()
    for index in range(10):
        local_port = 41000 + index
        remote_port = (53, 443)[index % 2]
        query = Ether() / IP(src="172.20.10.2", dst="172.20.10.1") / UDP(
            sport=local_port, dport=remote_port
        )
        query.time = index * 0.05
        capture._on_packet(query)

        reply = Ether() / IP(src="172.20.10.1", dst="172.20.10.2") / UDP(
            sport=remote_port, dport=local_port
        )
        reply.time = index * 0.05 + 0.01
        capture._on_packet(reply)

    assert capture.poll_rule_alerts() == []


def test_unmatched_udp_packets_to_ten_distinct_ports_trigger_port_scan():
    from scapy.all import Ether, IP, UDP

    capture = _capture_for_port_flag_tests()
    for index in range(10):
        packet = Ether() / IP(src="172.20.10.1", dst="172.20.10.2") / UDP(
            sport=30000 + index, dport=41000 + index
        )
        packet.time = index * 0.1
        capture._on_packet(packet)

    alerts = capture.poll_rule_alerts()
    assert len(alerts) == 1
    assert alerts[0]["distinct_count"] == 10
    assert alerts[0]["protocol_mix"] == "UDP"


def test_tcp_syn_scan_counts_probes_but_not_synack_or_rst_replies():
    from scapy.all import Ether, IP, TCP

    scan_capture = _capture_for_port_flag_tests()
    for index in range(10):
        packet = Ether() / IP(src="172.20.10.4", dst="172.20.10.2") / TCP(
            sport=50000, dport=1000 + index, flags="S"
        )
        packet.time = index * 0.1
        scan_capture._on_packet(packet)
    scan_alerts = scan_capture.poll_rule_alerts()
    assert len(scan_alerts) == 1
    assert scan_alerts[0]["distinct_count"] == 10

    for reply_flags in ("SA", "R"):
        reply_capture = _capture_for_port_flag_tests()
        for index in range(10):
            local_port = 42000 + index
            outbound = Ether() / IP(
                src="172.20.10.2", dst="172.20.10.4"
            ) / TCP(sport=local_port, dport=443, flags="S")
            outbound.time = index * 0.1
            reply_capture._on_packet(outbound)
            reply = Ether() / IP(
                src="172.20.10.4", dst="172.20.10.2"
            ) / TCP(sport=443, dport=local_port, flags=reply_flags)
            reply.time = index * 0.1 + 0.01
            reply_capture._on_packet(reply)
        assert reply_capture.poll_rule_alerts() == []


def test_outbound_flow_tracker_is_bounded_expires_and_is_deterministic():
    from scapy.all import Ether, IP, UDP

    from dashboard.live_capture import OutboundFlowTracker

    tracker = OutboundFlowTracker(ttl_seconds=60, max_entries=2)
    local_addresses = frozenset({"172.20.10.2"})
    outbound = [
        packet(index, "172.20.10.2", "172.20.10.1", 53 + index, protocol=17)
        for index in range(3)
    ]
    for item in outbound:
        tracker.record_outbound(item, local_addresses)
    assert len(tracker._flows) == 2

    reply = PacketRecord(
        timestamp=3,
        length=60,
        payload_length=0,
        src="172.20.10.1",
        dst="172.20.10.2",
        src_port=55,
        dst_port=40000,
        protocol=17,
        header_length=20,
    )
    assert tracker.matches_reply(reply, local_addresses)
    reply.timestamp = 64
    assert not tracker.matches_reply(reply, local_addresses)
    assert len(tracker._flows) == 0

    results = []
    for _ in range(2):
        capture = _capture_for_port_flag_tests()
        for index in range(10):
            item = Ether() / IP(
                src="172.20.10.4", dst="172.20.10.2"
            ) / UDP(sport=50000, dport=43000 + index)
            item.time = index * 0.1
            capture._on_packet(item)
        results.append(capture.poll_rule_alerts()[0]["distinct_count"])
    assert results == [10, 10]


def test_monitor_ip_as_fallback_protected_target_keeps_port_scan_detection():
    monitor_target = ipaddress.ip_network("172.20.10.4/32")
    detector = ScanHeuristic(
        distinct_hosts=20,
        distinct_ports=10,
        allowed_networks=LAN_ALLOWLIST,
        protected_hosts=(monitor_target,),
    )
    emitted = None
    for index in range(10):
        emitted = detector.process(
            packet(
                index * 0.1,
                "172.20.10.8",
                "172.20.10.4",
                3000 + index,
                6,
            )
        ) or emitted

    assert emitted is not None
    assert emitted["protected_target_ip"] == "172.20.10.4"


def test_current_capture_interface_address_can_be_used_as_dynamic_target(monkeypatch):
    from types import SimpleNamespace

    from dashboard.app import interface_ipv4_settings

    monkeypatch.setattr(
        "dashboard.app.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="3: wlp8s0 inet 172.31.44.8/24 brd 172.31.44.255 scope global dynamic wlp8s0\n",
        ),
    )

    assert interface_ipv4_settings("wlp8s0") == (
        "172.31.44.8",
        ipaddress.ip_network("172.31.44.0/24"),
    )


def test_icmp_unreachable_port_scan_uses_embedded_protected_target_and_port():
    from scapy.all import Ether, ICMP, IP, UDP
    from scapy.layers.inet import IPerror, UDPerror

    capture = LivePacketCapture(
        interface="lo",
        scan_distinct_hosts=20,
        scan_distinct_ports=10,
        scan_allowlist=LAN_ALLOWLIST,
        protected_targets=("172.20.10.2",),
    )
    alerts = []
    for index in range(10):
        raw = (
            Ether()
            / IP(src="172.20.10.2", dst="172.20.10.4")
            / ICMP(type=3, code=3)
            / IPerror(src="172.20.10.4", dst="172.20.10.2", proto=17)
            / UDPerror(sport=40000, dport=4000 + index)
        )
        parsed = Ether(bytes(raw))
        parsed.time = index * 0.1
        capture._on_packet(parsed)
        alerts.extend(capture.poll_rule_alerts())

    assert len(alerts) == 1
    assert alerts[0]["alert_type"] == "Possible port scan (rule-based)"
    assert alerts[0]["source_ip"] == "172.20.10.4"
    assert alerts[0]["dest_ip"] == "172.20.10.2"
    assert alerts[0]["protected_target_ip"] == "172.20.10.2"


def test_capture_tracks_protected_target_visibility_and_attacker_arp_requests():
    from scapy.all import ARP, Ether, IP

    capture = LivePacketCapture(
        interface="lo",
        protected_targets=("172.20.10.2",),
        attacker_ips=("172.20.10.4",),
    )
    packet_with_target = Ether() / IP(src="172.20.10.2", dst="172.20.10.4")
    packet_with_target.time = 1.0
    capture._on_packet(packet_with_target)
    arp_request = Ether() / ARP(
        op=1,
        hwsrc="00:11:22:33:44:55",
        psrc="172.20.10.4",
        pdst="172.20.10.2",
    )
    arp_request.time = 2.0
    capture._on_packet(arp_request)

    assert capture.target_visibility_counts["172.20.10.2"] == 2
    assert capture.arp_requests_by_source["172.20.10.4"] == 1
    assert capture.target_visibility(now=20.0)["172.20.10.2"]["status"] == "visible"


def test_only_one_rule_alert_per_source_per_sliding_window():
    detector = ScanHeuristic(
        distinct_hosts=5, window_seconds=2.0, allowed_networks=LAN_ALLOWLIST
    )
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
        scan_allowlist=LAN_ALLOWLIST,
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
        scan_allowlist=LAN_ALLOWLIST,
    )
    capture.arp_demo_only = True
    capture.arp_demo_hosts = demo_hosts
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
    assert capture.metrics["packets_dropped_demo_hosts"] == 6


def test_dashboard_rule_alert_is_separate_from_model_alert():
    from dashboard.app import make_rule_alert

    alert = make_rule_alert({
        "timestamp": 100.0,
        "source_ip": "172.20.10.4",
        "dest_ip": "multiple hosts",
        "alert_type": "Possible host discovery (rule-based)",
        "explanation": "Observed scan pattern. No block recommendation.",
        "protected_target_ip": "172.20.10.2",
    })

    assert alert["alert_source"] == "Rule"
    assert alert["traffic_label"] == "Live"
    assert alert["severity"] == "Review"
    assert alert["confidence"] is None
    assert alert["features"] is None
    assert "ood_score" not in alert
    assert "No block recommendation" in alert["llm_summary"]
    assert "target: 172.20.10.2" not in alert["llm_summary"]
    assert alert["protected_target_ip"] == "172.20.10.2"
    assert alert["confidence"] is None
    assert alert["observed_count"] == 0


def test_arp_who_has_sweep_triggers_after_six_distinct_targets():
    from scapy.all import ARP, Ether

    detector = ScanHeuristic(
        distinct_hosts=5, window_seconds=2.0, allowed_networks=LAN_ALLOWLIST
    )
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


def test_capture_correlates_arp_sweep_then_port_scan_from_same_sender():
    from scapy.all import ARP, Ether, IP, TCP

    capture = LivePacketCapture(
        interface="lo",
        scan_distinct_hosts=5,
        scan_distinct_ports=10,
        scan_window_seconds=2.0,
        scan_allowlist=LAN_ALLOWLIST,
        protected_targets=("172.20.10.2",),
    )
    capture.arp_allowlist = LAN_ALLOWLIST
    sender_mac = "00:11:22:33:44:55"
    for index in range(5):
        request = Ether(src=sender_mac) / ARP(
            op=1,
            hwsrc=sender_mac,
            psrc="172.20.10.4",
            pdst=f"172.20.10.{20 + index}",
        )
        request.time = index * 0.1
        capture._on_packet(request)

    for index in range(10):
        probe = Ether() / IP(
            src="172.20.10.4", dst="172.20.10.2"
        ) / TCP(sport=50000, dport=1000 + index, flags="S")
        probe.time = 1.0 + index * 0.05
        capture._on_packet(probe)

    alerts = capture.poll_rule_alerts()
    assert [item["alert_type"] for item in alerts] == [
        "Possible host discovery (rule-based, ARP sweep)",
        "Possible port scan (rule-based)",
    ]
    assert alerts[0]["source_mac"] == sender_mac
    assert alerts[0]["correlation_id"] == alerts[1]["correlation_id"]
    assert alerts[1]["correlated_alert_ids"] == [alerts[0]["alert_id"]]


def test_rule_alert_has_capture_timing_and_session_metadata():
    capture = LivePacketCapture(interface="lo", session_id="session-123")
    capture.started_at = 10.0
    capture.first_packet_at = 10.5
    capture._queue_rule_alert(
        {
            "timestamp": 11.0,
            "source_ip": "172.20.10.4",
            "dest_ip": "172.20.10.2",
            "alert_type": "Possible port scan (rule-based)",
            "observed_count": 10,
            "threshold": 10,
            "window_seconds": 2.0,
        }
    )

    alert = capture.poll_rule_alerts()[0]
    assert alert["session_id"] == "session-123"
    assert alert["capture_started_at"]
    assert alert["first_packet_captured_at"]
    assert alert["first_rule_threshold_at"]
    assert alert["rule_threshold_crossed_at"]
    assert alert["rule_alert_queued_at"]


def test_ip_host_discovery_ignores_public_destinations():
    from scapy.all import Ether, IP, TCP

    from dashboard.live_capture import packet_to_record

    detector = ScanHeuristic(
        distinct_hosts=5, allowed_networks=(ipaddress.ip_network("192.168.1.0/24"),)
    )
    alerts = []
    for index in range(6):
        raw = Ether(dst="00:11:22:33:44:55") / IP(
            src="192.168.1.37", dst=f"8.8.{index}.8"
        ) / TCP(dport=443)
        alerts.append(detector.process(packet_to_record(raw, timestamp=index * 0.1)))

    assert all(alert is None for alert in alerts)


def test_ip_host_discovery_counts_only_allowlisted_lan_targets_and_stores_them():
    from scapy.all import Ether, IP, TCP

    from dashboard.live_capture import packet_to_record

    allowlist = (ipaddress.ip_network("192.168.1.0/24"),)
    detector = ScanHeuristic(distinct_hosts=5, allowed_networks=allowlist)
    emitted = None
    for index in range(6):
        raw = Ether(dst="00:11:22:33:44:55") / IP(
            src="192.168.1.37", dst=f"192.168.1.{20 + index}"
        ) / TCP(dport=443)
        emitted = detector.process(packet_to_record(raw, timestamp=index * 0.1)) or emitted

    assert emitted is not None
    assert emitted["alert_type"] == "Possible host discovery (rule-based)"
    assert emitted["distinct_count"] == 5
    assert emitted["target_ips"] == [
        "192.168.1.20", "192.168.1.21", "192.168.1.22",
        "192.168.1.23", "192.168.1.24",
    ]
    assert all(
        ipaddress.ip_address(target).is_private
        and ipaddress.ip_address(target) in allowlist[0]
        for target in emitted["target_ips"]
    )


def test_three_lan_targets_plus_ten_public_targets_do_not_trigger_host_discovery():
    from scapy.all import Ether, IP, TCP

    from dashboard.live_capture import packet_to_record

    detector = ScanHeuristic(
        distinct_hosts=5,
        allowed_networks=(ipaddress.ip_network("192.168.1.0/24"),),
    )
    alerts = []
    destinations = [
        "192.168.1.20", "192.168.1.21", "192.168.1.22",
        *(f"8.8.{index}.8" for index in range(10)),
    ]
    for index, destination in enumerate(destinations):
        raw = Ether(dst="00:11:22:33:44:55") / IP(
            src="192.168.1.37", dst=destination
        ) / TCP(dport=443)
        alerts.append(detector.process(packet_to_record(raw, timestamp=index * 0.1)))

    assert not any(
        alert and alert["alert_type"] == "Possible host discovery (rule-based)"
        for alert in alerts
    )


def test_ip_scan_scope_ignores_multicast_link_local_broadcast_and_out_of_allowlist():
    from scapy.all import Ether, IP, TCP

    from dashboard.live_capture import packet_to_record

    detector = ScanHeuristic(
        distinct_hosts=5,
        allowed_networks=(ipaddress.ip_network("192.168.1.0/24"),),
    )
    destinations = [
        "224.0.0.251",
        "169.254.1.8",
        "255.255.255.255",
        "192.168.2.10",
    ] * 2
    alerts = []
    for index, destination in enumerate(destinations):
        raw = Ether(dst="00:11:22:33:44:55") / IP(
            src="192.168.1.37", dst=destination
        ) / TCP(dport=443)
        alerts.append(detector.process(packet_to_record(raw, timestamp=index * 0.1)))

    assert alerts == [None] * len(destinations)


def test_local_host_rule_is_independent_of_public_drop_setting():
    from scapy.all import Ether, IP, TCP

    import dashboard.live_capture as capture_module
    from dashboard.traffic_safety import flow_is_allowed

    emitted_by_setting = []
    for drop_public in (False, True):
        capture = LivePacketCapture(
            interface="lo",
            address_filter=lambda source, dest, setting=drop_public: flow_is_allowed(
                source,
                dest,
                allowlist=(ipaddress.ip_network("192.168.1.0/24"),),
                drop_public=setting,
            ),
            scan_distinct_hosts=5,
            scan_allowlist=(ipaddress.ip_network("192.168.1.0/24"),),
        )
        for index in range(6):
            raw = Ether(dst="00:11:22:33:44:55") / IP(
                src="192.168.1.37", dst=f"192.168.1.{30 + index}"
            ) / TCP(dport=443)
            capture._on_packet(raw)
            capture.last_packet_time = index * 0.1
        emitted_by_setting.extend(capture.poll_rule_alerts())

    assert len(emitted_by_setting) == 2
    assert emitted_by_setting[0]["target_ips"] == emitted_by_setting[1]["target_ips"]


def test_ip_host_rule_target_list_is_capped():
    from scapy.all import Ether, IP, TCP

    from dashboard.live_capture import packet_to_record

    detector = ScanHeuristic(
        distinct_hosts=25,
        allowed_networks=(ipaddress.ip_network("192.168.0.0/16"),),
    )
    emitted = None
    for index in range(25):
        raw = Ether(dst="00:11:22:33:44:55") / IP(
            src="192.168.1.37", dst=f"192.168.{index // 250}.{index % 250 + 1}"
        ) / TCP(dport=443)
        emitted = detector.process(packet_to_record(raw, timestamp=index * 0.05)) or emitted

    assert emitted is not None
    assert len(emitted["target_ips"]) == 20
    assert emitted["targets_truncated"] is True
    assert "list capped at 20" in emitted["explanation"]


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


def test_benign_calibration_flushes_and_processes_open_flows():
    from calibrate_benign import flush_open_capture

    capture = LivePacketCapture(interface="lo")
    capture.assembler.add_packet(packet(
        1.0, "192.168.1.37", "192.168.1.20", port=443, protocol=6
    ))
    processed_flows = []
    processed_rules = []

    flush_open_capture(capture, processed_flows.extend, processed_rules.extend)

    assert len(processed_flows) == 1
    assert processed_flows[0].packet_count == 1
    assert processed_rules == []
    assert capture.metrics["ip_flows_built"] == 1
    assert capture.assembler.flows == {}


def test_packet_drop_counters_account_for_every_callback_packet(monkeypatch):
    from scapy.all import Ether, IP, Raw, TCP

    from dashboard.traffic_safety import flow_filter_reason

    allowlist = (ipaddress.ip_network("192.168.1.0/24"),)
    denylist = (ipaddress.ip_network("192.168.1.50/32"),)
    demo_hosts = (ipaddress.ip_network("192.168.1.37/32"),)
    settings = {
        "allowlist": allowlist,
        "denylist": denylist,
        "drop_public": True,
        "demo_only": True,
        "demo_hosts": demo_hosts,
    }
    capture = LivePacketCapture(
        interface="lo",
        address_filter=lambda source, dest: flow_is_allowed(
            source, dest, **settings
        ),
        address_filter_reason=lambda source, dest: flow_filter_reason(
            source, dest, **settings
        ),
    )

    def frame(source, destination):
        return Ether() / IP(src=source, dst=destination) / TCP(dport=443)

    frames = [
        frame("192.168.1.37", "192.168.1.10"),
        frame("192.168.1.37", "8.8.8.8"),
        frame("10.0.0.1", "10.0.0.2"),
        frame("192.168.1.37", "192.168.1.50"),
        frame("192.168.1.37", "255.255.255.255"),
        frame("192.168.1.37", "224.0.0.251"),
        frame("169.254.1.8", "192.168.1.10"),
        frame("192.168.1.20", "192.168.1.21"),
        Ether() / Raw(load=b"not an IP packet"),
    ]
    for frame_packet in frames:
        capture._on_packet(frame_packet)

    drops = sum(
        value for name, value in capture.metrics.items()
        if name.startswith("packets_dropped_")
    )
    assert capture.metrics["packets_captured"] == len(frames)
    assert capture.metrics["packets_accepted"] == 1
    assert drops == capture.metrics["packets_captured"] - capture.metrics["packets_accepted"]
    assert capture.metrics["packets_dropped_allowlist_miss"] == 1
    assert capture.metrics["packets_dropped_denylist"] == 1
    assert capture.metrics["packets_dropped_broadcast"] == 1
    assert capture.metrics["packets_dropped_demo_hosts"] == 1
    assert capture.metrics["packets_dropped_public"] == 1
    assert capture.metrics["packets_dropped_multicast"] == 1
    assert capture.metrics["packets_dropped_link_local"] == 1
    assert capture.metrics["packets_dropped_non_ip"] == 1
    assert capture.metrics["packets_dropped_bpf"] == 0


def test_packet_processing_exception_is_logged_and_later_frames_continue(
    monkeypatch, caplog
):
    from scapy.all import Ether, IP, TCP

    import dashboard.live_capture as capture_module

    capture = LivePacketCapture(interface="lo")
    original = capture_module.packet_to_record
    calls = 0

    def fail_first_frame(packet):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise KeyError("proto")
        return original(packet)

    monkeypatch.setattr(capture_module, "packet_to_record", fail_first_frame)
    packet = Ether() / IP(src="192.168.1.37", dst="192.168.1.20") / TCP(dport=443)
    capture._safe_on_packet(packet)
    capture._safe_on_packet(packet)

    assert capture.metrics["packets_captured"] == 2
    assert capture.metrics["packets_accepted"] == 1
    assert capture.metrics["packets_dropped_processing_error"] == 1
    error_records = [
        record for record in caplog.records
        if record.message == "capture_packet_processing_failed"
    ]
    assert len(error_records) == 1
    assert error_records[0].exception_type == "KeyError"
    assert error_records[0].exception_message == "'proto'"
    assert "IP" in error_records[0].packet_context["layers"]


def test_ipv6_udp_frame_is_converted_and_filtered_without_processing_error():
    from scapy.all import Ether, IPv6, UDP
    from dashboard.live_capture import packet_to_record

    packet = (
        Ether()
        / IPv6(src="fe80::1", dst="ff02::fb", nh=17)
        / UDP(sport=5353, dport=5353)
    )
    record = packet_to_record(packet)

    assert record is not None
    assert record.src == "fe80::1"
    assert record.dst == "ff02::fb"
    assert record.protocol == 17
    assert record.header_length == 40
