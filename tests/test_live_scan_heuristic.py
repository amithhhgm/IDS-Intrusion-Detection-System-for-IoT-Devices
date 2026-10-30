import ipaddress
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from dashboard.live_capture import (
    LivePacketCapture,
    PacketRecord,
    ScanHeuristic,
    detect_interface,
)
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
    assert len(emitted) == 2
    assert emitted[0]["alert_type"] == "Possible host discovery (rule-based)"
    assert emitted[0]["distinct_count"] == 5
    assert emitted[1]["alert_id"] == emitted[0]["alert_id"]
    assert emitted[1]["alert_update"] is True
    assert emitted[1]["distinct_count"] == 6
    assert emitted[0]["target_ips"] == [
        "172.20.10.10", "172.20.10.11", "172.20.10.12",
        "172.20.10.13", "172.20.10.14",
    ]
    assert "Counted targets:" in emitted[0]["explanation"]
    assert emitted[0]["protocol_mix"] == "ICMP"
    assert "172.20.10.4" in emitted[0]["explanation"]
    assert "2 s" in emitted[0]["explanation"]
    assert "No block recommendation" in emitted[0]["explanation"]


def test_icmp_echo_sweep_is_not_host_discovery_or_arp():
    detector = ScanHeuristic(
        distinct_hosts=3, window_seconds=2.0, allowed_networks=LAN_ALLOWLIST
    )
    alerts = [
        detector.process(PacketRecord(
            index * 0.1, 60, 8, "172.20.10.4",
            f"172.20.10.{20 + index}", 0, 0, 1, 20,
            flags=set(), icmp_type=8,
        ))
        for index in range(3)
    ]

    alert = next(item for item in alerts if item is not None)
    assert alert["alert_type"] == "Recon-PingSweep (rule-based)"
    assert alert["protocol_mix"] == "ICMP"
    assert alert["target_ips"] == [
        "172.20.10.20", "172.20.10.21", "172.20.10.22",
    ]
    assert not detector._arp_targets


def test_capture_path_recognizes_scapy_icmp_echo_sweep():
    from scapy.all import Ether, ICMP, IP

    capture = LivePacketCapture(
        interface="lo",
        scan_distinct_hosts=3,
        scan_window_seconds=2.0,
        scan_allowlist=LAN_ALLOWLIST,
    )
    for index in range(3):
        packet = (
            Ether()
            / IP(src="172.20.10.4", dst=f"172.20.10.{50 + index}")
            / ICMP(type=8, code=0)
        )
        packet.time = index * 0.1
        capture._on_packet(packet)

    alerts = capture.poll_rule_alerts()
    assert len(alerts) == 1
    assert alerts[0]["alert_type"] == "Recon-PingSweep (rule-based)"
    assert alerts[0]["protocol_mix"] == "ICMP"
    assert alerts[0]["target_ips"] == [
        "172.20.10.50", "172.20.10.51", "172.20.10.52",
    ]
    assert capture.metrics["arp_packets_seen"] == 0


def test_capture_path_recognizes_ipv6_icmp_echo_sweep():
    from scapy.all import Ether, IPv6
    from scapy.layers.inet6 import ICMPv6EchoRequest

    capture = LivePacketCapture(
        interface="lo",
        scan_distinct_hosts=3,
        scan_window_seconds=2.0,
        scan_allowlist=(ipaddress.ip_network("fd20:10::/64"),),
    )
    for index in range(3):
        packet = (
            Ether()
            / IPv6(src="fd20:10::4", dst=f"fd20:10::{50 + index}")
            / ICMPv6EchoRequest()
        )
        packet.time = index * 0.1
        capture._on_packet(packet)

    alerts = capture.poll_rule_alerts()
    assert len(alerts) == 1
    assert alerts[0]["alert_type"] == "Recon-PingSweep (rule-based)"
    assert alerts[0]["protocol_mix"] == "ICMPv6"
    assert alerts[0]["target_ips"] == [
        "fd20:10::50", "fd20:10::51", "fd20:10::52",
    ]


def test_arp_and_icmp_sweeps_are_tracked_as_separate_protocols():
    detector = ScanHeuristic(
        distinct_hosts=3, window_seconds=2.0, allowed_networks=LAN_ALLOWLIST
    )
    arp_alert = None
    for index in range(3):
        arp_alert = detector.process_arp_request(
            "172.20.10.4", "00:11:22:33:44:55",
            f"172.20.10.{30 + index}", index * 0.1,
        ) or arp_alert
    icmp_alerts = [
        detector.process(PacketRecord(
            0.5 + index * 0.1, 60, 8, "172.20.10.4",
            f"172.20.10.{40 + index}", 0, 0, 1, 20,
            flags=set(), icmp_type=8,
        ))
        for index in range(3)
    ]

    assert arp_alert is not None
    assert arp_alert["alert_type"] == "Possible host discovery (rule-based, ARP sweep)"
    assert arp_alert["protocol_mix"] == "ARP"
    ping_alert = next(item for item in icmp_alerts if item is not None)
    assert ping_alert["alert_type"] == "Recon-PingSweep (rule-based)"
    assert ping_alert["protocol_mix"] == "ICMP"


def test_capture_interface_environment_override_is_honored(monkeypatch):
    monkeypatch.setenv("CAPTURE_INTERFACE", "tailscale0")

    assert detect_interface() == "tailscale0"


def test_tailscale_addresses_are_valid_scan_targets():
    detector = ScanHeuristic(
        distinct_hosts=20,
        distinct_ports=3,
        allowed_networks=(ipaddress.ip_network("100.64.0.0/10"),),
        protected_hosts=(ipaddress.ip_network("100.71.117.121/32"),),
    )
    alerts = [
        detector.process(
            packet(
                index * 0.1,
                "100.97.176.59",
                "100.71.117.121",
                1000 + index,
                protocol=6,
            )
        )
        for index in range(3)
    ]

    assert alerts[-1] is not None
    assert alerts[-1]["alert_type"] == "Possible port scan (rule-based)"


def test_noarp_capture_skips_arp_detection_without_crashing(monkeypatch):
    from scapy.all import ARP, Ether

    class NoARPResult:
        stdout = "7: tailscale0: <NOARP,POINTOPOINT,UP> mtu 1280\n"

    monkeypatch.setattr(
        "dashboard.live_capture.subprocess.run",
        lambda *args, **kwargs: NoARPResult(),
    )
    capture = LivePacketCapture(interface="tailscale0")
    packet = Ether() / ARP(
        op=1,
        hwsrc="00:11:22:33:44:55",
        psrc="100.64.0.2",
        pdst="100.64.0.1",
    )

    capture._on_packet(packet)

    assert capture.arp_enabled is False
    assert capture.poll_rule_alerts() == []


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


def test_repeated_connection_attempts_trigger_and_update_same_alert():
    detector = ScanHeuristic(
        distinct_hosts=20,
        distinct_ports=50,
        window_seconds=2.0,
        brute_force_threshold=5,
        brute_force_window_seconds=10.0,
        allowed_networks=LAN_ALLOWLIST,
    )
    alerts = [
        detector.process(
            packet(index * 1.0, "172.20.10.4", "172.20.10.2", 22, protocol=6)
        )
        for index in range(6)
    ]

    emitted = [alert for alert in alerts if alert is not None]
    assert len(emitted) == 2
    assert emitted[0]["alert_type"] == "Repeated connection attempts (rule-based)"
    assert emitted[0]["observed_count"] == 5
    assert emitted[1]["alert_id"] == emitted[0]["alert_id"]
    assert emitted[1]["alert_update"] is True
    assert emitted[1]["observed_count"] == 6
    assert emitted[1]["dest_ip"] == "172.20.10.2"
    assert emitted[1]["destination_port"] == 22


def _expanded_detector(**overrides):
    settings = {
        "distinct_hosts": 5,
        "distinct_ports": 10,
        "window_seconds": 2.0,
        "brute_force_threshold": 5,
        "brute_force_window_seconds": 10.0,
        "flood_threshold": 4,
        "flood_window_seconds": 2.0,
        "flood_source_threshold": 3,
        "slowloris_threshold": 3,
        "slowloris_window_seconds": 30.0,
        "slowloris_min_open_seconds": 5.0,
        "vulnerability_scan_threshold": 6,
        "os_scan_threshold": 5,
        "allowed_networks": LAN_ALLOWLIST,
    }
    settings.update(overrides)
    return ScanHeuristic(**settings)


def _expanded_packet(timestamp, source, protocol, port=443, flags=None, destination="172.20.10.2"):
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
        flags=set(flags or ()),
    )


@pytest.mark.parametrize(
    ("name", "packets", "expected"),
    [
        (
            "ping",
            [
                _expanded_packet(i * 0.1, "172.20.10.4", 1, flags={"echo-request"},
                                 destination=f"172.20.10.{20 + i}")
                for i in range(5)
            ],
            "Recon-PingSweep",
        ),
        (
            "os",
            [
                _expanded_packet(i * 0.1, "172.20.10.4", 6, 1000 + i,
                                 flags={"syn", flag})
                for i, flag in enumerate(("fin", "rst", "psh"))
            ],
            "Recon-OSScan",
        ),
        (
            "vulnerability",
            [
                _expanded_packet(
                    i * 0.05, "172.20.10.4", 6, 1000 + (i % 3), {"syn"}
                )
                for i in range(6)
            ],
            "VulnerabilityScan",
        ),
        (
            "udp",
            [_expanded_packet(i * 0.1, "172.20.10.4", 17, 53) for i in range(4)],
            "DoS-UDP_Flood",
        ),
        (
            "tcp",
            [_expanded_packet(i * 0.1, "172.20.10.4", 6, 22, {"urg"})
             for i in range(4)],
            "DoS-TCP_Flood",
        ),
        (
            "http",
            [_expanded_packet(i * 0.1, "172.20.10.4", 6, 80, {"ack"})
             for i in range(4)],
            "DoS-HTTP_Flood",
        ),
        (
            "icmp",
            [_expanded_packet(i * 0.1, "172.20.10.4", 1, flags={"echo-request"})
             for i in range(4)],
            "DoS-ICMP_Flood",
        ),
        (
            "ack",
            [_expanded_packet(i * 0.1, "172.20.10.4", 6, 22, {"ack"})
             for i in range(4)],
            "DoS-ACK_Fragmentation",
        ),
        (
            "pshack",
            [_expanded_packet(i * 0.1, "172.20.10.4", 6, 22, {"psh", "ack"})
             for i in range(4)],
            "DoS-PSHACK_FLOOD",
        ),
        (
            "rstfin",
            [_expanded_packet(i * 0.1, "172.20.10.4", 6, 22, {"rst"})
             for i in range(4)],
            "DoS-RSTFINFLOOD",
        ),
    ],
)
def test_expanded_rule_signatures_are_named(name, packets, expected):
    detector = _expanded_detector(
        flood_threshold=100
        if name == "vulnerability"
        else 4
    )
    emitted = [detector.process(item) for item in packets]
    alert = next(item for item in reversed(emitted) if item is not None)
    assert expected in alert["alert_type"], name
    assert "Repeated connection" not in alert["alert_type"]


def test_syn_flood_and_slowloris_are_distinct_from_brute_force():
    detector = _expanded_detector()
    syn_alerts = [
        detector.process(_expanded_packet(i * 0.1, "172.20.10.4", 6, 22, {"syn"}))
        for i in range(4)
    ]
    syn_alerts.append(
        detector.process(_expanded_packet(1.4, "172.20.10.4", 6, 22, {"syn"}))
    )
    assert "DoS-SYN_Flood" in next(item for item in syn_alerts if item)["alert_type"]

    slow_detector = _expanded_detector()
    slow_alerts = _held_open_http_connections(slow_detector)
    assert "DoS-SlowLoris" in next(item for item in slow_alerts if item)["alert_type"]


def test_completed_high_rate_handshakes_do_not_trigger_syn_flood():
    detector = _expanded_detector(
        flood_threshold=4,
        flood_window_seconds=0.001,
    )
    emitted = []
    for index in range(20):
        source_port = 44000 + index
        timestamp = index * 0.005
        emitted.append(detector.process(PacketRecord(
            timestamp, 60, 0,
            "172.20.10.4", "172.20.10.2", source_port, 80,
            6, 40, {"syn"},
        )))
        detector.observe_tcp_context(PacketRecord(
            timestamp + 0.001, 60, 0,
            "172.20.10.2", "172.20.10.4", 80, source_port,
            6, 40, {"syn", "ack"},
        ))
        emitted.append(detector.observe_tcp_context(PacketRecord(
            timestamp + 0.002, 60, 0,
            "172.20.10.4", "172.20.10.2", source_port, 80,
            6, 40, {"ack"},
        )))
    emitted.append(detector.process(PacketRecord(
        1.2, 60, 0,
        "172.20.10.4", "172.20.10.2", 45000, 80,
        6, 40, {"syn"},
    )))

    assert not any(
        alert and "SYN_Flood" in alert["alert_type"] for alert in emitted
    )


def test_uncompleted_syn_burst_still_triggers_syn_flood_only():
    detector = _expanded_detector(flood_threshold=4)
    emitted = [
        detector.process(_expanded_packet(i * 0.005, "172.20.10.4", 6, 22, {"syn"}))
        for i in range(4)
    ]
    emitted.append(
        detector.process(_expanded_packet(1.4, "172.20.10.4", 6, 22, {"syn"}))
    )

    labels = {
        alert["alert_type"]
        for alert in emitted
        if alert is not None
    }
    assert any("DoS-SYN_Flood" in label for label in labels)
    assert not any("TCP_Flood" in label for label in labels)


def test_mixed_unclassified_tcp_flags_still_trigger_generic_tcp_flood():
    detector = _expanded_detector(flood_threshold=4)
    emitted = [
        detector.process(
            _expanded_packet(
                index * 0.1,
                "172.20.10.4",
                6,
                22,
                {"urg", "ece"},
            )
        )
        for index in range(4)
    ]

    alert = next(item for item in emitted if item is not None)
    assert alert["alert_type"] == "DoS-TCP_Flood (rule-based)"


def _held_open_http_connections(detector, *, complete_request=False):
    server = "172.20.10.2"
    client = "172.20.10.4"
    emitted = []
    for index in range(3):
        source_port = 41000 + index
        emitted.append(detector.process(PacketRecord(
            index * 0.01, 60, 0, client, server, source_port, 80, 6, 40, {"syn"}
        )))
        emitted.append(detector.process(PacketRecord(
            index * 0.01 + 0.001, 60, 0, server, client, 80, source_port, 6, 40,
            {"syn", "ack"},
        )))
        emitted.append(detector.process(PacketRecord(
            index * 0.01 + 0.002, 60, 0, client, server, source_port, 80, 6, 40,
            {"ack"},
        )))
    for index in range(3):
        source_port = 41000 + index
        request = (
            b"GET / HTTP/1.1\r\nHost: example.test\r\n\r\n"
            if complete_request
            else b"GET / HTTP/1.1\r\nHost: example.test\r\n"
        )
        emitted.append(detector.process(PacketRecord(
            5.1 + index * 0.01, 100, 30, client, server, source_port, 80, 6, 40,
            {"psh", "ack"}, request,
        )))
    return emitted


def test_syn_scan_synack_rst_sequences_do_not_trigger_slowloris():
    detector = _expanded_detector(slowloris_threshold=3)
    emitted = []
    client, server = "172.20.10.4", "172.20.10.2"
    for index in range(51):
        source_port = 42000 + index
        timestamp = index * 0.02
        emitted.append(detector.process(PacketRecord(
            timestamp, 60, 0, client, server, source_port, 22, 6, 40, {"syn"}
        )))
        emitted.append(detector.process(PacketRecord(
            timestamp + 0.001, 60, 0, server, client, 22, source_port, 6, 40,
            {"syn", "ack"},
        )))
        emitted.append(detector.process(PacketRecord(
            timestamp + 0.002, 40, 0, client, server, source_port, 22, 6, 40,
            {"rst"},
        )))

    assert not any(
        alert and "SlowLoris" in alert["alert_type"] for alert in emitted
    )


def test_slowloris_detects_established_connections_held_without_completed_request():
    detector = _expanded_detector(slowloris_threshold=3)

    emitted = _held_open_http_connections(detector)

    alert = next(
        item for item in emitted
        if item and "SlowLoris" in item["alert_type"]
    )
    assert alert["alert_type"].startswith("DoS-SlowLoris")
    assert alert["observed_count"] == 3
    assert alert["threshold"] == 3


def test_slowloris_slow_headers_survive_long_lived_reply_side_handshakes():
    detector = _expanded_detector(slowloris_threshold=10)
    emitted = []
    client, server = "172.20.10.4", "172.20.10.2"

    for index in range(12):
        source_port = 46000 + index
        timestamp = index * 0.005
        emitted.append(detector.process(PacketRecord(
            timestamp, 60, 0, client, server, source_port, 80, 6, 40, {"syn"}
        )))
        detector.observe_tcp_context(PacketRecord(
            timestamp + 0.001, 60, 0, server, client, 80, source_port, 6, 40,
            {"syn", "ack"},
        ))
        emitted.append(detector.observe_tcp_context(PacketRecord(
            timestamp + 0.002, 60, 0, client, server, source_port, 80, 6, 40,
            {"ack"},
        )))

    for index in range(12):
        source_port = 46000 + index
        partial_header = (
            f"GET /?{index} HTTP/1.1\r\n"
            f"Host: example.test\r\n"
            f"X-Slow-Header-{index}: waiting"
        ).encode()
        emitted.append(detector.observe_tcp_context(PacketRecord(
            6.0 + index * 0.005, 120, len(partial_header), client, server,
            source_port, 80, 6, 40, {"psh", "ack"}, partial_header,
        )))

    # Slow headers continue arriving while the original sockets stay open.
    continuation = b" for the remainder of the value"
    emitted.append(detector.observe_tcp_context(PacketRecord(
        120.0, 80, len(continuation), client, server, 46000, 80, 6, 40,
        {"psh", "ack"}, continuation,
    )))

    slowloris_alerts = [
        alert for alert in emitted
        if alert and "SlowLoris" in alert["alert_type"]
    ]
    assert slowloris_alerts
    assert slowloris_alerts[0]["observed_count"] >= 10
    assert detector._tcp_handshakes[
        (client, server, 46000, 80)
    ]["established"] is not None


def test_capture_reply_path_detects_slowloris_partial_headers():
    from scapy.all import Ether, IP, TCP, Raw

    capture = _capture_for_port_flag_tests(slowloris_threshold=3)
    client, server = "172.20.10.4", "172.20.10.2"
    for index in range(3):
        source_port = 47000 + index
        timestamp = index * 0.005
        packets = (
            Ether() / IP(src=client, dst=server) / TCP(
                sport=source_port, dport=80, flags="S"
            ),
            Ether() / IP(src=server, dst=client) / TCP(
                sport=80, dport=source_port, flags="SA"
            ),
            Ether() / IP(src=client, dst=server) / TCP(
                sport=source_port, dport=80, flags="A"
            ),
            Ether() / IP(src=client, dst=server) / TCP(
                sport=source_port, dport=80, flags="PA"
            ) / Raw(load=(
                f"GET /?{index} HTTP/1.1\r\n"
                "Host: example.test\r\n"
                f"X-Slow-{index}: waiting"
            ).encode()),
        )
        for item, packet_time in zip(
            packets,
            (timestamp, timestamp + 0.001, timestamp + 0.002, 6.0 + index * 0.005),
        ):
            item.time = packet_time
            capture._on_packet(item)

    alerts = capture.poll_rule_alerts()
    assert any("DoS-SlowLoris" in alert["alert_type"] for alert in alerts)


def test_slowloris_excludes_connections_with_completed_http_headers():
    detector = _expanded_detector(slowloris_threshold=3)

    emitted = _held_open_http_connections(detector, complete_request=True)

    assert not any(
        alert and "SlowLoris" in alert["alert_type"] for alert in emitted
    )


def test_slowloris_requires_observed_partial_http_request():
    detector = _expanded_detector(slowloris_threshold=3)
    emitted = []
    client, server = "172.20.10.4", "172.20.10.2"
    for index in range(3):
        source_port = 43000 + index
        emitted.append(detector.process(PacketRecord(
            index * 0.01, 60, 0, client, server, source_port, 22, 6, 40, {"syn"}
        )))
        emitted.append(detector.process(PacketRecord(
            index * 0.01 + 0.001, 60, 0, server, client, 22, source_port, 6, 40,
            {"syn", "ack"},
        )))
        emitted.append(detector.process(PacketRecord(
            index * 0.01 + 0.002, 60, 0, client, server, source_port, 22, 6, 40,
            {"ack"},
        )))
    emitted.extend(
        detector.process(PacketRecord(
            5.1 + index * 0.01, 60, 0, client, server, 43000 + index, 22, 6, 40,
            {"ack"},
        ))
        for index in range(3)
    )

    assert not any(
        alert and "SlowLoris" in alert["alert_type"] for alert in emitted
    )


def test_syn_flood_dos_ddos_boundary_uses_distinct_source_threshold():
    detector = _expanded_detector()
    alerts = []
    for index in range(4):
        source = "172.20.10.4" if index < 2 else "172.20.10.5"
        alerts.append(detector.process(
            _expanded_packet(index * 0.1, source, 6, 22, {"syn"})
        ))
    alerts.append(detector.process(
        _expanded_packet(1.4, "172.20.10.4", 6, 22, {"syn"})
    ))
    assert "DoS-SYN_Flood" in next(item for item in alerts if item)["alert_type"]

    detector = _expanded_detector()
    alerts = []
    for index in range(4):
        source = f"172.20.10.{4 + index}"
        alerts.append(detector.process(
            _expanded_packet(index * 0.1, source, 6, 22, {"syn"})
        ))
    alerts.append(detector.process(
        _expanded_packet(1.4, "172.20.10.8", 6, 22, {"syn"})
    ))
    assert "DDoS-SynonymousIP_Flood" in next(item for item in alerts if item)["alert_type"]


def test_closed_port_syn_scan_responses_do_not_count_as_rst_fin_flood():
    detector = _expanded_detector(flood_threshold=100, distinct_ports=1000)
    emitted = []
    for index in range(150):
        source_port = 40000 + index
        destination_port = 1 + index
        syn = PacketRecord(
            timestamp=index * 0.01,
            length=60,
            payload_length=0,
            src="172.20.10.4",
            dst="172.20.10.5",
            src_port=source_port,
            dst_port=destination_port,
            protocol=6,
            header_length=40,
            flags={"syn"},
        )
        rst = PacketRecord(
            timestamp=index * 0.01 + 0.001,
            length=40,
            payload_length=0,
            src="172.20.10.5",
            dst="172.20.10.4",
            src_port=destination_port,
            dst_port=source_port,
            protocol=6,
            header_length=40,
            flags={"rst"},
        )
        emitted.extend((detector.process(syn), detector.process(rst)))

    flood_alerts = [
        alert for alert in emitted
        if alert and any(
            label in alert["alert_type"]
            for label in ("RSTFINFLOOD", "PSHACK_FLOOD")
        )
    ]
    assert flood_alerts == []


def test_unsolicited_rst_flood_still_triggers_rstfin_rule():
    detector = _expanded_detector(flood_threshold=100)
    emitted = []
    for index in range(100):
        packet = PacketRecord(
            timestamp=index * 0.01,
            length=40,
            payload_length=0,
            src="172.20.10.4",
            dst="172.20.10.5",
            src_port=40000,
            dst_port=22,
            protocol=6,
            header_length=40,
            flags={"rst"},
        )
        emitted.append(detector.process(packet))

    alert = next(item for item in emitted if item is not None)
    assert "DoS-RSTFINFLOOD" in alert["alert_type"]
    assert alert["observed_count"] == 100


def test_established_connection_pshack_responses_do_not_count_as_flood():
    detector = _expanded_detector(flood_threshold=4)
    client = "172.20.10.4"
    server = "172.20.10.5"
    flow = [
        _expanded_packet(0.0, client, 6, 443, {"syn"}, destination=server),
        PacketRecord(0.01, 60, 0, server, client, 443, 40000, 6, 40, {"syn", "ack"}),
        PacketRecord(0.02, 60, 0, client, server, 40000, 443, 6, 40, {"ack"}),
    ]
    emitted = [detector.process(packet) for packet in flow]
    emitted.extend(
        detector.process(
            PacketRecord(
                timestamp=0.1 + index * 0.1,
                length=100,
                payload_length=20,
                src=server,
                dst=client,
                src_port=443,
                dst_port=40000,
                protocol=6,
                header_length=40,
                flags={"psh", "ack"},
            )
        )
        for index in range(10)
    )
    assert not any(
        alert and "PSHACK_FLOOD" in alert["alert_type"] for alert in emitted
    )


def test_unsolicited_pshack_flood_still_triggers_rule():
    detector = _expanded_detector(flood_threshold=4)
    emitted = [
        detector.process(
            PacketRecord(
                timestamp=index * 0.1,
                length=100,
                payload_length=20,
                src="172.20.10.4",
                dst="172.20.10.5",
                src_port=40000,
                dst_port=443,
                protocol=6,
                header_length=40,
                flags={"psh", "ack"},
            )
        )
        for index in range(4)
    ]
    alert = next(item for item in emitted if item is not None)
    assert "DoS-PSHACK_FLOOD" in alert["alert_type"]


def test_occasional_connections_do_not_trigger_repeated_attempt_rule():
    detector = ScanHeuristic(
        distinct_hosts=20,
        distinct_ports=50,
        window_seconds=2.0,
        brute_force_threshold=5,
        brute_force_window_seconds=10.0,
        allowed_networks=LAN_ALLOWLIST,
    )
    alerts = [
        detector.process(
            packet(index * 60.0, "172.20.10.4", "172.20.10.2", 22, protocol=6)
        )
        for index in range(4)
    ]

    assert alerts == [None, None, None, None]


def test_brute_force_and_port_scan_rules_can_fire_for_same_source():
    detector = ScanHeuristic(
        distinct_hosts=20,
        distinct_ports=5,
        window_seconds=2.0,
        brute_force_threshold=5,
        brute_force_window_seconds=10.0,
        allowed_networks=LAN_ALLOWLIST,
    )
    initial = []
    for index in range(5):
        initial.append(detector.process(
            packet(index * 0.1, "172.20.10.4", "172.20.10.2", 22, protocol=6)
        ))
    returned = []
    for index in range(5):
        returned.append(detector.process(
            packet(0.5 + index * 0.1, "172.20.10.4", "172.20.10.2", 1000 + index, protocol=6)
        ))

    pending = detector.poll_pending_alerts()
    all_alerts = [item for item in initial + returned if item] + pending
    assert any("Repeated connection" in item["alert_type"] for item in all_alerts)
    assert any("port scan" in item["alert_type"] for item in all_alerts)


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

    assert sum(alert is not None for alert in first_alerts) == 2
    assert all(alert is not None for alert in within_window)
    assert sum(alert is not None for alert in after_window) == 6
    assert first_alerts[4]["alert_id"] == first_alerts[5]["alert_id"]
    assert after_window[0]["alert_id"] != first_alerts[4]["alert_id"]


def test_rule_alert_updates_in_place_without_duplicate_queue_records():
    capture = LivePacketCapture(
        interface="lo",
        scan_distinct_hosts=5,
        scan_window_seconds=2.0,
        scan_allowlist=LAN_ALLOWLIST,
    )
    for index in range(6):
        alert = capture.scan_heuristic.process(
            packet(index * 0.1, "172.20.10.4", f"172.20.10.{10 + index}")
        )
        if alert is not None:
            capture._queue_rule_alert(alert)

    queued = capture.poll_rule_alerts()
    assert len(queued) == 1
    assert queued[0]["observed_count"] == 6
    assert queued[0]["evidence_strength_ratio"] == pytest.approx(1.2)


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
    assert emitted["distinct_count"] == 6
    assert emitted["protocol_mix"] == "ARP"
    assert "172.20.10.4" in emitted["explanation"]
    assert "No block recommendation" in emitted["explanation"]


def test_stable_arp_replies_do_not_trigger_spoofing_rule():
    detector = _expanded_detector(arp_spoof_threshold=3)
    replies = []
    for index in range(8):
        timestamp = index * 0.1
        replies.append(detector.process_arp_reply(
            "172.20.10.1",
            "ba:14:4d:cb:30:64",
            "172.20.10.4",
            timestamp + 0.01,
        ))

    assert replies == [None] * 8
    assert detector._arp_bindings["172.20.10.1"][0] == "ba:14:4d:cb:30:64"


def test_one_off_arp_mac_change_does_not_trigger_spoofing_rule():
    detector = _expanded_detector(arp_spoof_threshold=3)
    detector.process_arp_request(
        "172.20.10.4", "00:11:22:33:44:55", "172.20.10.1", 0.9
    )
    detector.process_arp_reply(
        "172.20.10.1", "ba:14:4d:cb:30:64", "172.20.10.4", 1.0
    )

    alert = detector.process_arp_reply(
        "172.20.10.1", "80:32:53:f8:96:c5", "172.20.10.4", 2.0
    )

    assert alert is None


def test_repeated_conflicting_arp_replies_trigger_spoofing_rule():
    detector = _expanded_detector(arp_spoof_threshold=3)
    detector.process_arp_request(
        "172.20.10.4", "00:11:22:33:44:55", "172.20.10.1", 0.9
    )
    detector.process_arp_reply(
        "172.20.10.1", "ba:14:4d:cb:30:64", "172.20.10.4", 1.0
    )
    alerts = [
        detector.process_arp_reply(
            "172.20.10.1",
            "80:32:53:f8:96:c5",
            "172.20.10.4",
            3.0 + index * 0.1,
        )
        for index in range(3)
    ]

    alert = next(item for item in alerts if item is not None)
    assert alert["alert_type"] == "MITM-ArpSpoofing (rule-based)"
    assert alert["observed_count"] == 3
    assert alert["threshold"] == 3
    assert alert["conflicting_replies"] == 3
    assert alert["unsolicited_replies"] == 3
    assert alert["corroborated_count"] == 3
    assert alert["arp_claimed_ip"] == "172.20.10.1"
    assert alert["arp_claimed_mac"] == "80:32:53:f8:96:c5"


def test_capture_path_detects_scapy_arp_spoof_replies():
    from scapy.all import ARP, Ether

    capture = LivePacketCapture(
        interface="lo",
        scan_distinct_hosts=3,
        scan_allowlist=LAN_ALLOWLIST,
        protected_targets=("172.20.10.4",),
        arp_spoof_threshold=3,
        arp_spoof_window_seconds=10.0,
    )
    capture.arp_allowlist = LAN_ALLOWLIST
    request = Ether(src="00:11:22:33:44:55") / ARP(
        op=1,
        hwsrc="00:11:22:33:44:55",
        psrc="172.20.10.4",
        pdst="172.20.10.1",
    )
    request.time = 9.9
    capture._on_packet(request)
    legit = Ether(src="ba:14:4d:cb:30:64") / ARP(
        op=2,
        hwsrc="ba:14:4d:cb:30:64",
        psrc="172.20.10.1",
        hwdst="00:11:22:33:44:55",
        pdst="172.20.10.4",
    )
    legit.time = 10.0
    capture._on_packet(legit)
    alerts = []
    for index in range(3):
        reply = Ether(src="80:32:53:f8:96:c5") / ARP(
            op=2,
            hwsrc="80:32:53:f8:96:c5",
            psrc="172.20.10.1",
            hwdst="00:11:22:33:44:55",
            pdst="172.20.10.4",
        )
        reply.time = 12.0 + index * 0.1
        capture._on_packet(reply)
        alerts.extend(capture.poll_rule_alerts())

    assert len(alerts) == 1
    assert alerts[0]["alert_type"] == "MITM-ArpSpoofing (rule-based)"
    assert alerts[0]["protocol_mix"] == "ARP"
    assert alerts[0]["source_mac"] == "80:32:53:f8:96:c5"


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
    assert emitted["distinct_count"] == 6
    assert emitted["target_ips"] == [
        "192.168.1.20", "192.168.1.21", "192.168.1.22",
        "192.168.1.23", "192.168.1.24", "192.168.1.25",
    ]
    assert all(
        ipaddress.ip_address(target).is_private
        and ipaddress.ip_address(target) in allowlist[0]
        for target in emitted["target_ips"]
    )


def test_demo_hosts_are_added_to_effective_capture_allowlist():
    from dashboard.traffic_safety import effective_capture_allowlist

    configured = (ipaddress.ip_network("10.37.0.0/24"),)
    demo_hosts = (
        ipaddress.ip_network("172.20.10.4/32"),
        ipaddress.ip_network("172.20.10.5/32"),
    )

    allowlist = effective_capture_allowlist(
        configured,
        ipaddress.ip_network("192.168.1.0/24"),
        demo_hosts_only=True,
        demo_hosts=demo_hosts,
    )

    assert allowlist == configured + demo_hosts


def test_demo_hosts_only_does_not_derive_interface_subnet():
    from dashboard.traffic_safety import effective_capture_allowlist

    demo_host = ipaddress.ip_network("172.20.10.4/32")
    assert effective_capture_allowlist(
        (),
        ipaddress.ip_network("192.168.1.0/24"),
        demo_hosts_only=True,
        demo_hosts=(demo_host,),
    ) == (demo_host,)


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


def test_gateway_is_excluded_from_rule_sources_and_targets():
    from dashboard.live_capture import PacketRecord, ScanHeuristic

    detector = ScanHeuristic(
        distinct_hosts=2,
        allowed_networks=(ipaddress.ip_network("172.20.10.0/28"),),
        excluded_ips=("172.20.10.1",),
    )
    packet = PacketRecord(
        timestamp=1.0,
        length=60,
        payload_length=0,
        src="172.20.10.1",
        dst="172.20.10.4",
        src_port=1234,
        dst_port=80,
        protocol=6,
        header_length=20,
        flags={"syn"},
    )
    assert detector.process(packet) is None
    assert detector.process_arp_request(
        "172.20.10.8", "aa:bb:cc:dd:ee:ff", "172.20.10.1", 1.0
    ) is None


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
