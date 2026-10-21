import sys
import ipaddress
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from dashboard.rule_alerts import (
    add_evidence_fields,
    correlate_rule_alert,
    evidence_band,
    group_alerts_for_display,
    non_technical_rule_summary,
    rule_severity,
    rule_target_details,
)


@pytest.mark.parametrize(
    ("ratio", "band"),
    [
        (0.0, "Weak"),
        (1.999, "Weak"),
        (2.0, "Moderate"),
        (4.999, "Moderate"),
        (5.0, "Strong"),
        (20.0, "Strong"),
        (20.001, "Very strong"),
    ],
)
def test_evidence_band_boundaries(ratio, band):
    assert evidence_band(ratio) == band


def test_evidence_fields_keep_rule_confidence_null_and_map_severity():
    alert = add_evidence_fields(
        {
            "confidence": 0.99,
            "observed_count": 191,
            "threshold": 5,
            "window_seconds": 2.0,
        }
    )

    assert alert["confidence"] is None
    assert alert["evidence_strength_ratio"] == pytest.approx(38.2)
    assert alert["evidence_band"] == "Very strong"
    assert alert["rate_per_second"] == pytest.approx(95.5)
    assert rule_severity("Weak") == "Review"
    assert rule_severity("Moderate") == "Review"
    assert rule_severity("Strong") == "High"
    assert rule_severity("Very strong") == "High"
    assert rule_severity("Very strong", corroborated=True) == "Critical"


def fake_rule(source, kind, timestamp, count=191, threshold=5):
    alert = {
        "rule_alert": True,
        "source_ip": source,
        "dest_ip": "multiple hosts",
        "class_name": kind,
        "timestamp_epoch": timestamp,
        "timestamp": timestamp,
        "observed_count": count,
        "threshold": threshold,
        "window_seconds": 2.0,
        "confidence": None,
    }
    add_evidence_fields(alert)
    alert["severity"] = rule_severity(alert["evidence_band"])
    return alert


def test_correlates_different_rules_from_same_sender_within_five_minutes():
    first = fake_rule("172.20.10.4", "Possible host discovery (rule-based, ARP sweep)", 100)
    second = fake_rule("172.20.10.4", "Possible port scan (rule-based)", 150, 201, 10)

    related = correlate_rule_alert(second, [first])

    assert related == [first]
    assert first["correlation_id"] == second["correlation_id"]
    assert first["severity"] == "Critical"
    assert second["severity"] == "Critical"
    grouped = group_alerts_for_display([first, second])
    assert len(grouped) == 1
    assert grouped[0]["kind"] == "incident"
    assert grouped[0]["alerts"] == [first, second]


def test_arp_rule_correlates_by_sender_mac_when_ip_changed():
    first = fake_rule("172.20.10.4", "ARP sweep", 100)
    first["source_mac"] = "00:11:22:33:44:55"
    second = fake_rule("172.20.10.9", "ARP sweep", 150)
    second["source_mac"] = "00:11:22:33:44:55"

    related = correlate_rule_alert(second, [first])

    assert related == [first]
    assert first["correlation_id"] == second["correlation_id"]


@pytest.mark.parametrize(
    ("second_source", "second_timestamp", "correlates"),
    [
        ("172.20.10.5", 120, False),
        ("172.20.10.4", 401, False),
    ],
)
def test_does_not_correlate_different_senders_or_beyond_five_minutes(
    second_source, second_timestamp, correlates
):
    first = fake_rule("172.20.10.4", "ARP sweep", 100)
    second = fake_rule(second_source, "port scan", second_timestamp, 25, 10)

    assert bool(correlate_rule_alert(second, [first])) is correlates
    assert "correlation_id" not in first
    assert "correlation_id" not in second


def test_rule_target_wording_distinguishes_arp_range_and_port_host():
    arp_details = rule_target_details(
        {
            "class_name": "Possible host discovery (rule-based, ARP sweep)",
            "observed_count": 191,
            "scanned_range": "172.20.10.0/24",
            "protected_target_ip": "172.20.10.71",
        }
    )
    port_details = rule_target_details(
        {
            "class_name": "Possible port scan (rule-based)",
            "observed_count": 12,
            "dest_ip": "172.20.10.71",
            "protected_target_ip": "172.20.10.71",
            "port_sample": list(range(1, 11)),
        }
    )

    assert arp_details == [
        "Scanned range: 172.20.10.0/24 (191 distinct targets seen)",
        "Protected host (this monitor): 172.20.10.71",
    ]
    assert port_details == [
        "Target host: 172.20.10.71",
        "Ports probed: 12, sample: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10",
    ]


def test_non_technical_summary_describes_network_mapping():
    summary = non_technical_rule_summary(
        {
            "class_name": "Possible host discovery (rule-based, ARP sweep)",
            "source_ip": "172.28.221.253",
            "observed_count": 191,
        }
    )
    assert summary == (
        "A device on your network (172.28.221.253) quickly checked 191 addresses "
        "to find which devices are connected; this behavior is commonly used "
        "to map a network."
    )


def test_repeat_alerts_group_for_live_hygiene_without_dropping_members():
    first = fake_rule("172.20.10.4", "Possible host discovery (rule-based)", 100)
    second = fake_rule("172.20.10.4", "Possible host discovery (rule-based)", 102)

    groups = group_alerts_for_display([first, second])

    assert len(groups) == 1
    assert groups[0]["kind"] == "repeat"
    assert groups[0]["alerts"] == [first, second]


def test_rule_export_adds_evidence_fields_and_preserves_legacy_fields(tmp_path):
    import json

    from dashboard.production import ALERT_EXPORT_FIELDS, export_alerts, persist_alert

    alert = fake_rule(
        "172.20.10.4",
        "Possible host discovery (rule-based, ARP sweep)",
        100,
    )
    alert.update(
        {
            "alert_id": "fake-rule",
            "label": -2,
            "dest_ip": "00:11:22:33:44:55",
            "severity": "Review",
            "alert_source": "Rule",
            "traffic_label": "Live",
            "target_ips": ["172.20.10.1"],
            "targets_truncated": False,
            "protected_target_ip": "172.20.10.71",
            "mitre_attack": "T1018 Remote System Discovery",
            "correlation_id": "fake-incident",
            "explanation": "Synthetic test evidence",
        }
    )
    database = tmp_path / "alerts.sqlite"
    persist_alert(alert, database)
    exported = json.loads(export_alerts(database, "json"))[0]

    assert {
        "alert_id", "timestamp", "source_ip", "dest_ip", "label",
        "class_name", "confidence", "severity", "target_ips",
        "protected_target_ip",
    } <= set(ALERT_EXPORT_FIELDS)
    assert exported["confidence"] is None
    assert exported["evidence_strength_ratio"] == pytest.approx(38.2)
    assert exported["evidence_band"] == "Very strong"
    assert exported["observed_count"] == 191
    assert exported["threshold"] == 5
    assert exported["window_seconds"] == 2.0
    assert exported["rate_per_second"] == pytest.approx(95.5)
    assert exported["correlation_id"] == "fake-incident"


def test_scapy_built_arp_and_port_scan_alerts_produce_evidence_fields():
    from scapy.all import ARP, Ether, IP, TCP

    from dashboard.app import make_rule_alert
    from dashboard.live_capture import LivePacketCapture

    allowlist = (ipaddress.ip_network("172.20.10.0/24"),)
    protected_ip = "172.20.10.71"
    capture = LivePacketCapture(
        interface="lo",
        scan_distinct_hosts=5,
        scan_distinct_ports=10,
        scan_window_seconds=2.0,
        scan_allowlist=allowlist,
        protected_targets=(protected_ip,),
    )
    capture.arp_allowlist = allowlist
    arp_alert = None
    for index in range(6):
        packet = Ether(src="00:11:22:33:44:55") / ARP(
            op=1,
            hwsrc="00:11:22:33:44:55",
            psrc="172.20.10.4",
            pdst=f"172.20.10.{10 + index}",
        )
        packet.time = 100.0 + index * 0.1
        capture._on_packet(packet)
        alerts = capture.poll_rule_alerts()
        if alerts:
            arp_alert = make_rule_alert(alerts[-1])
    assert arp_alert is not None
    assert arp_alert["confidence"] is None
    assert arp_alert["observed_count"] == 5
    assert arp_alert["threshold"] == 5
    assert arp_alert["evidence_band"] == "Weak"
    assert "Scanned range: 172.20.10.0/24" in rule_target_details(arp_alert)[0]
    assert rule_target_details(arp_alert)[1] == f"Protected host (this monitor): {protected_ip}"
    assert "target:" not in arp_alert["llm_summary"]

    port_alert = None
    for index in range(10):
        packet = (
            Ether()
            / IP(src="172.20.10.4", dst=protected_ip)
            / TCP(sport=40000, dport=1000 + index, flags="S")
        )
        packet.time = 200.0 + index * 0.1
        capture._on_packet(packet)
        alerts = capture.poll_rule_alerts()
        if alerts:
            port_alert = make_rule_alert(alerts[-1])
    assert port_alert is not None
    assert port_alert["confidence"] is None
    assert port_alert["observed_count"] == 10
    assert port_alert["threshold"] == 10
    assert rule_target_details(port_alert)[0] == f"Target host: {protected_ip}"
