"""Validation for live-capture settings before packet capture can start."""

from __future__ import annotations

import math
from typing import Any

from config import LIVE_CONFIG_ERRORS
from dashboard.traffic_safety import (
    parse_demo_hosts,
    parse_iot_device_ips,
    parse_networks,
)


def validate_live_capture_settings(
    *,
    interface: Any,
    flow_timeout: Any,
    bpf_filter: Any,
    allowlist: Any,
    denylist: Any,
    broadcast_cidrs: Any,
    drop_public: Any,
    capture_promiscuous: Any = False,
    demo_hosts_only: Any,
    demo_hosts: Any,
    iot_device_ips: Any = "",
    monitor_ip: Any = "",
    ood_threshold: Any,
    source_ip_windows: Any,
    source_window_packets: Any,
    source_window_seconds: Any,
    scan_distinct_hosts: Any,
    scan_distinct_ports: Any,
    scan_window_seconds: Any,
    brute_force_threshold: Any = 5,
    brute_force_window_seconds: Any = 10.0,
    flood_threshold: Any = 100,
    flood_window_seconds: Any = 2.0,
    flood_source_threshold: Any = 3,
    slowloris_threshold: Any = 10,
    slowloris_window_seconds: Any = 30.0,
    slowloris_min_open_seconds: Any = 5.0,
    arp_spoof_threshold: Any = 3,
    arp_spoof_window_seconds: Any = 10.0,
    vulnerability_scan_threshold: Any = 30,
    vulnerability_scan_window_seconds: Any = 30.0,
    os_scan_threshold: Any = 5,
    source_alert_rate_limit: Any = 20,
    source_alert_window_seconds: Any = 60.0,
    capture_stall_seconds: Any = 10,
    capture_max_restarts: Any = 5,
) -> list[str]:
    """Return clear validation errors; an empty list means settings are safe to use."""
    errors = list(LIVE_CONFIG_ERRORS)

    if not isinstance(interface, str) or not interface.strip():
        errors.append("Capture interface must be a non-empty string")
    if not isinstance(bpf_filter, str):
        errors.append("BPF filter must be a string")

    for name, value in (
        ("Drop public endpoints", drop_public),
        ("Promiscuous capture", capture_promiscuous),
        ("Demo hosts only", demo_hosts_only),
        ("Source-IP windowing", source_ip_windows),
    ):
        if not isinstance(value, bool):
            errors.append(f"{name} must be a boolean")

    for name, value, minimum, maximum in (
        ("Flow timeout", flow_timeout, 5.0, 3600.0),
        ("OOD threshold", ood_threshold, 0.0, 1.0),
        ("Source window seconds", source_window_seconds, 0.1, 60.0),
        ("Scan window seconds", scan_window_seconds, 0.1, 60.0),
        ("Brute-force window seconds", brute_force_window_seconds, 0.1, 3600.0),
        ("Flood window seconds", flood_window_seconds, 0.1, 3600.0),
        ("SlowLoris window seconds", slowloris_window_seconds, 1.0, 3600.0),
        ("SlowLoris minimum open seconds", slowloris_min_open_seconds, 0.1, 3600.0),
        ("ARP spoof window seconds", arp_spoof_window_seconds, 0.1, 3600.0),
        ("Vulnerability-scan window seconds", vulnerability_scan_window_seconds, 1.0, 3600.0),
        ("Source alert-rate window seconds", source_alert_window_seconds, 1.0, 3600.0),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{name} must be numeric")
        elif not math.isfinite(value) or not minimum <= value <= maximum:
            errors.append(f"{name} must be between {minimum:g} and {maximum:g}")

    for name, value, minimum, maximum in (
        ("Source window packet count", source_window_packets, 1, 1000),
        ("Distinct host threshold", scan_distinct_hosts, 1, 1000),
        ("Distinct port threshold", scan_distinct_ports, 1, 65535),
        ("Brute-force threshold", brute_force_threshold, 1, 10000),
        ("Flood threshold", flood_threshold, 1, 1000000),
        ("Flood source threshold", flood_source_threshold, 1, 1000),
        ("SlowLoris threshold", slowloris_threshold, 1, 1000000),
        ("ARP spoof threshold", arp_spoof_threshold, 1, 1000000),
        ("Vulnerability-scan threshold", vulnerability_scan_threshold, 1, 1000000),
        ("OS-scan threshold", os_scan_threshold, 1, 65535),
        ("Per-source ML alert limit", source_alert_rate_limit, 1, 10000),
        ("Capture stall timeout", capture_stall_seconds, 1, 3600),
        ("Capture max restarts", capture_max_restarts, 0, 100),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append(f"{name} must be an integer")
        elif not minimum <= value <= maximum:
            errors.append(f"{name} must be between {minimum} and {maximum}")

    for name, value in (
        ("Capture allowlist", allowlist),
        ("Capture denylist", denylist),
        ("Broadcast CIDRs", broadcast_cidrs),
    ):
        try:
            parse_networks(value)
        except (TypeError, ValueError) as exc:
            errors.append(f"{name} contains an invalid IP address or CIDR: {exc}")

    try:
        parsed_demo_hosts = parse_demo_hosts(demo_hosts)
    except (TypeError, ValueError) as exc:
        errors.append(f"Demo hosts must be individual IP addresses: {exc}")
    else:
        if demo_hosts_only and not parsed_demo_hosts:
            errors.append("Demo-hosts-only is enabled but no demo host IPs are configured")

    try:
        parse_iot_device_ips(iot_device_ips)
    except (TypeError, ValueError) as exc:
        errors.append(f"IoT device IPs must be individual IP addresses: {exc}")

    if monitor_ip:
        try:
            parsed_monitor = parse_iot_device_ips(monitor_ip)
            if len(parsed_monitor) != 1:
                errors.append("Monitor IP must be one individual IP address")
        except (TypeError, ValueError) as exc:
            errors.append(f"Monitor IP must be an individual IP address: {exc}")

    return list(dict.fromkeys(errors))
