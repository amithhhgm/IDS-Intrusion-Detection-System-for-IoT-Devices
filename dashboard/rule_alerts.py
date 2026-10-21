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
    ratio = count / threshold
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


def group_alerts_for_display(alerts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group correlated incidents and near-duplicate rule cards without altering records."""
    ordered = sorted(
        alerts,
        key=lambda item: _event_time(item) if _event_time(item) is not None else float("-inf"),
    )
    groups: list[dict[str, Any]] = []
    incident_groups: dict[str, dict[str, Any]] = {}
    repeat_groups: dict[tuple[str, str], dict[str, Any]] = {}
    for alert in ordered:
        if alert.get("rule_alert") and alert.get("correlation_id"):
            correlation_id = str(alert["correlation_id"])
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

        if alert.get("rule_alert"):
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
    return []
