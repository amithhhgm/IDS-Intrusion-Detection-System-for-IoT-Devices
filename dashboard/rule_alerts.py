"""Evidence presentation and correlation for deterministic rule alerts."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

EVIDENCE_BAND_CUTOFFS = (
    (2.0, "Weak"),
    (5.0, "Moderate"),
    (20.0, "Strong"),
)
RULE_CORRELATION_SECONDS = 5 * 60
RULE_SEVERITY_CORROBORATION_SECONDS = 60
ADVISORY_TRAILER = "This is advisory only; the IDS does not block automatically."
RULE_ADVISORIES = {
    "port_scan": (
        "Check whether the source should be running a scan at all; review which "
        "ports were probed against services that are actually listening, and "
        "consider rate-limiting or firewalling the source if it is unauthorized."
    ),
    "host_discovery": (
        "Check whether the source is an authorized administrator or scanning tool; "
        "isolate it at the router if it is not."
    ),
    "arp_spoofing": (
        "Verify the claimed IP-to-MAC mapping with the device owner; consider static "
        "ARP entries for critical hosts and enable Dynamic ARP Inspection with DHCP "
        "snooping on managed switches. Review ARP monitoring telemetry."
    ),
    "repeated_connection": (
        "Identify the target service and port (for example SSH on sshd), then "
        "check authentication logs and account-lockout logs for failures. Consider a "
        "temporary IP block or stricter rate-limiting on that port; rotate "
        "credentials if any attempt "
        "may have succeeded."
    ),
    "ping_sweep": (
        "Check whether the source is an authorized discovery tool; review the "
        "hosts probed and rate-limit or isolate the source if the sweep is not expected."
    ),
    "os_scan": (
        "Review the TCP probe pattern and whether OS fingerprinting was authorized; "
        "limit exposure of the probed services and firewall the source if needed."
    ),
    "vulnerability_scan": (
        "Review the targeted services and scan scripts against approved testing "
        "activity; patch exposed services and rate-limit or firewall unauthorized scans."
    ),
    "syn_flood": (
        "Enable SYN cookies and firewall/upstream SYN rate-limiting; inspect the "
        "target service for exhaustion. The IDS does not block ports automatically."
    ),
    "udp_flood": (
        "Use upstream filtering and traffic shaping for the targeted UDP service; "
        "confirm whether the destination port is expected to be exposed."
    ),
    "tcp_flood": (
        "Apply upstream filtering and TCP rate-limiting for the targeted service; "
        "check capacity and connection exhaustion at the destination."
    ),
    "http_flood": (
        "Use WAF and application-layer rate-limiting for the targeted web service; "
        "review request and origin logs for abusive clients."
    ),
    "icmp_flood": (
        "Apply upstream ICMP filtering or rate-limiting and verify that the target "
        "needs to receive echo traffic."
    ),
    "ack_fragmentation": (
        "Inspect firewall and upstream telemetry for malformed ACK traffic; apply "
        "stateful filtering and rate-limiting at the network edge."
    ),
    "pshack_flood": (
        "Apply stateful TCP filtering and upstream rate-limiting; inspect the target "
        "service for connection exhaustion."
    ),
    "rstfin_flood": (
        "Apply stateful filtering and upstream rate-limiting for the RST/FIN flood; "
        "check the target service and network edge capacity."
    ),
    "slowloris": (
        "Tune web-server connection timeouts and concurrent-connection limits; use "
        "WAF or proxy protection for slow incomplete HTTP sessions."
    ),
    "unknown": (
        "Review the rule-specific evidence and confirm whether the source activity "
        "is authorized."
    ),
}


def rule_advisory(rule_type: str) -> str:
    """Return the advisory for a normalized rule type."""
    return f"{RULE_ADVISORIES.get(rule_type, RULE_ADVISORIES['unknown'])} {ADVISORY_TRAILER}"


def recommended_next_step(alert: dict[str, Any]) -> str:
    """Map an alert to its rule-specific advisory without sharing rule text."""
    text = str(alert.get("class_name", alert.get("alert_type", ""))).lower()
    if "arp spoof" in text or "mitm-arpspoofing" in text:
        rule_type = "arp_spoofing"
    elif "repeated connection" in text or "brute force" in text:
        rule_type = "repeated_connection"
    elif "slowloris" in text:
        rule_type = "slowloris"
    elif "synonymousip" in text or "syn_flood" in text:
        rule_type = "syn_flood"
    elif "udp_flood" in text:
        rule_type = "udp_flood"
    elif "http_flood" in text:
        rule_type = "http_flood"
    elif "icmp_flood" in text:
        rule_type = "icmp_flood"
    elif "ack_fragmentation" in text:
        rule_type = "ack_fragmentation"
    elif "pshack" in text:
        rule_type = "pshack_flood"
    elif "rstfin" in text:
        rule_type = "rstfin_flood"
    elif "tcp_flood" in text:
        rule_type = "tcp_flood"
    elif "vulnerabilityscan" in text or "vulnerability scan" in text:
        rule_type = "vulnerability_scan"
    elif "osscan" in text or "os scan" in text:
        rule_type = "os_scan"
    elif "pingsweep" in text or "ping sweep" in text:
        rule_type = "ping_sweep"
    elif "port scan" in text:
        rule_type = "port_scan"
    elif "host discovery" in text or "arp sweep" in text:
        rule_type = "host_discovery"
    else:
        rule_type = "unknown"
    advisory = rule_advisory(rule_type)
    if rule_type == "repeated_connection":
        port = alert.get("destination_port", alert.get("dest_port"))
        if port is not None:
            advisory = advisory.replace(
                "Identify the target service and port",
                f"Identify the target service on port {port}",
            )
    return advisory


def evidence_band(ratio: float) -> str:
    if ratio < EVIDENCE_BAND_CUTOFFS[0][0]:
        return "Weak"
    if ratio < EVIDENCE_BAND_CUTOFFS[1][0]:
        return "Moderate"
    if ratio <= EVIDENCE_BAND_CUTOFFS[2][0]:
        return "Strong"
    return "Very strong"


def add_evidence_fields(alert: dict[str, Any]) -> dict[str, Any]:
    """Attach a fixed-threshold evidence summary without creating ML confidence."""
    count = int(alert["observed_count"])
    threshold = int(alert["threshold"])
    window = float(alert["window_seconds"])
    corroborated_count = min(
        max(int(alert.get("corroborated_count", 0)), 0),
        count,
    )
    ratio = (count + corroborated_count) / threshold
    alert.update(
        {
            "confidence": None,
            "evidence_strength_ratio": ratio,
            "evidence_band": evidence_band(ratio),
            "rate_per_second": count / window if window > 0 else 0.0,
        }
    )
    return alert


def rule_severity(band: str, corroborated: bool = False) -> str:
    if band in ("Weak", "Moderate"):
        return "Review"
    if band == "Very strong" and corroborated:
        return "Critical"
    return "High"


def _event_time(alert: dict[str, Any]) -> float | None:
    value = alert.get("timestamp_epoch")
    if isinstance(value, (int, float)):
        return float(value)
    value = alert.get("timestamp")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value).timestamp()
        except ValueError:
            return None
    return None


def _distinct_rule_types(alerts: list[dict[str, Any]]) -> bool:
    return len({str(alert.get("class_name", alert.get("alert_type", ""))) for alert in alerts}) > 1


def _same_rule_sender(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    previous_ip = previous.get("source_ip")
    current_ip = current.get("source_ip")
    if previous_ip and current_ip and previous_ip == current_ip:
        return True
    previous_mac = previous.get("source_mac")
    current_mac = current.get("source_mac")
    return bool(previous_mac and current_mac and previous_mac == current_mac)


def correlate_rule_alert(
    alert: dict[str, Any],
    history: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Assign one incident ID to different rules from one sender within five minutes."""
    current_time = _event_time(alert)
    if current_time is None:
        return []
    related = [
        previous
        for previous in history
        if previous.get("rule_alert")
        and _same_rule_sender(previous, alert)
        and (previous_time := _event_time(previous)) is not None
        and abs(current_time - previous_time) <= RULE_CORRELATION_SECONDS
    ]
    if not related:
        return []

    old_ids = {
        str(previous["correlation_id"])
        for previous in related
        if previous.get("correlation_id")
    }
    correlation_id = next(
        (previous.get("correlation_id") for previous in related if previous.get("correlation_id")),
        None,
    ) or uuid.uuid4().hex
    alert["correlation_id"] = correlation_id
    for previous in history:
        if (
            previous in related
            or previous.get("correlation_id") in old_ids
        ):
            previous["correlation_id"] = correlation_id

    severity_related = [
        previous
        for previous in related
        if (previous_time := _event_time(previous)) is not None
        and abs(current_time - previous_time) <= RULE_SEVERITY_CORROBORATION_SECONDS
    ]
    if severity_related and _distinct_rule_types([*severity_related, alert]):
        if alert.get("evidence_band") == "Very strong":
            alert["severity"] = "Critical"
        for previous in severity_related:
            if previous.get("evidence_band") == "Very strong":
                previous["severity"] = "Critical"
    return related


def group_alerts_for_display(
    alerts: list[dict[str, Any]],
    *,
    group_repeats: bool = True,
) -> list[dict[str, Any]]:
    """Group display cards without altering alert records."""
    ordered = sorted(
        alerts,
        key=lambda item: _event_time(item) if _event_time(item) is not None else float("-inf"),
    )
    groups: list[dict[str, Any]] = []
    incident_groups: dict[str, dict[str, Any]] = {}
    repeat_groups: dict[tuple[str, str], dict[str, Any]] = {}
    correlation_types: dict[str, set[str]] = {}
    for alert in ordered:
        correlation_id = alert.get("correlation_id")
        if alert.get("rule_alert") and correlation_id:
            correlation_types.setdefault(str(correlation_id), set()).add(
                str(alert.get("class_name", alert.get("alert_type", "")))
            )
    for alert in ordered:
        if alert.get("rule_alert") and alert.get("correlation_id"):
            correlation_id = str(alert["correlation_id"])
            if not group_repeats and len(correlation_types[correlation_id]) == 1:
                pass
            else:
                group = incident_groups.get(correlation_id)
                if group is None:
                    group = {
                        "kind": "incident",
                        "correlation_id": correlation_id,
                        "alerts": [],
                    }
                    incident_groups[correlation_id] = group
                    groups.append(group)
                group["alerts"].append(alert)
                continue

        if group_repeats and alert.get("rule_alert"):
            repeat_key = (
                str(alert.get("source_ip", "")),
                str(alert.get("class_name", "")),
            )
            prior = repeat_groups.get(repeat_key)
            if prior is not None:
                prior_alert = prior["alerts"][-1]
                prior_time = _event_time(prior_alert)
                current_time = _event_time(alert)
                cooldown = float(alert.get("cooldown_seconds") or 2.0)
                if (
                    prior_time is not None
                    and current_time is not None
                    and 0 <= current_time - prior_time <= cooldown
                ):
                    prior["alerts"].append(alert)
                    continue

        group = {
            "kind": "repeat" if alert.get("rule_alert") else "alert",
            "alerts": [alert],
        }
        groups.append(group)
        if alert.get("rule_alert"):
            repeat_groups[(
                str(alert.get("source_ip", "")),
                str(alert.get("class_name", "")),
            )] = group
    return groups


def non_technical_rule_summary(alert: dict[str, Any]) -> str:
    source = alert.get("source_ip", "A device")
    count = int(alert.get("observed_count") or alert.get("distinct_count") or 0)
    if "arp spoof" in str(alert.get("class_name", "")).lower():
        claimed_ip = alert.get("arp_claimed_ip", source)
        claimed_mac = alert.get("arp_claimed_mac", alert.get("source_mac", "unknown MAC"))
        recipient = alert.get("arp_recipient_ip", alert.get("dest_ip", "a device"))
        return (
            f"ARP replies repeatedly claimed that {claimed_ip} belongs to "
            f"{claimed_mac} when sent to {recipient}; this may indicate that "
            "network traffic is being redirected."
        )
    if "ARP sweep" in str(alert.get("class_name", "")):
        return (
            f"A device on your network ({source}) quickly checked {count} addresses "
            "to find which devices are connected; this behavior is commonly used "
            "to map a network."
        )
    if "port scan" in str(alert.get("class_name", "")).lower():
        target = alert.get("protected_target_ip") or alert.get("dest_ip", "a host")
        return (
            f"A device on your network ({source}) checked {count} ports on {target}; "
            "this behavior can be used to discover network services."
        )
    return (
        f"A device on your network ({source}) quickly checked {count} addresses "
        "to find connected devices; this behavior can be used to map a network."
    )


def rule_target_details(alert: dict[str, Any]) -> list[str]:
    """Return distinct, concise target wording for host discovery and port scans."""
    count = int(alert.get("observed_count") or alert.get("distinct_count") or 0)
    if "arp spoof" in str(alert.get("class_name", "")).lower():
        details = [
            f"Claimed binding: {alert.get('arp_claimed_ip', alert.get('source_ip'))} "
            f"is-at {alert.get('arp_claimed_mac', alert.get('source_mac', 'Unknown'))}",
            f"Recipient: {alert.get('arp_recipient_ip', alert.get('dest_ip', 'Unknown'))}",
            (
                f"Conflicting replies: {alert.get('conflicting_replies', count)}; "
                f"unsolicited: {alert.get('unsolicited_replies', 0)}; "
                f"both signals: {alert.get('corroborated_count', 0)}"
            ),
        ]
        return details
    if "ARP sweep" in str(alert.get("class_name", "")):
        details = []
        if alert.get("scanned_range"):
            details.append(
                f"Scanned range: {alert['scanned_range']} "
                f"({count} distinct targets seen)"
            )
        if alert.get("protected_target_ip"):
            details.append(
                f"Protected host (this monitor): {alert['protected_target_ip']}"
            )
        return details
    if "port scan" in str(alert.get("class_name", "")).lower():
        ports = alert.get("port_sample") or []
        return [
            f"Target host: {alert.get('protected_target_ip') or alert.get('dest_ip')}",
            f"Ports probed: {count}, sample: {', '.join(map(str, ports[:10])) or 'not recorded'}",
        ]
    if "repeated connection" in str(alert.get("class_name", "")).lower():
        return [
            f"Target host: {alert.get('dest_ip', 'Unknown')}",
            f"Target port: {alert.get('destination_port', alert.get('dest_port', 'Unknown'))}",
        ]
    return []
