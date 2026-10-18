"""Capture benign live traffic and report raw-model false positives."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, OrderedDict, deque
from datetime import datetime, timezone
from pathlib import Path

from config import (
    LABEL_MAP, LIVE_CAPTURE_ALLOWLIST, LIVE_CAPTURE_BPF,
    LIVE_CAPTURE_BROADCAST_CIDRS, LIVE_CAPTURE_DENYLIST,
    LIVE_CAPTURE_DROP_PUBLIC, LIVE_CAPTURE_PROMISCUOUS,
    LIVE_CAPTURE_SOURCE_IP_WINDOWS,
    LIVE_DEMO_HOSTS, LIVE_DEMO_HOSTS_ONLY, LIVE_OOD_THRESHOLD,
    LIVE_SCAN_DISTINCT_HOSTS, LIVE_SCAN_DISTINCT_PORTS,
    LIVE_SCAN_WINDOW_SECONDS, LIVE_SOURCE_ALERT_RATE_LIMIT,
    LIVE_SOURCE_ALERT_WINDOW_SECONDS, LIVE_SOURCE_WINDOW_PACKETS,
    LIVE_SOURCE_WINDOW_SECONDS, REPORT_DIR,
)
from dashboard.app import (
    LOW_CONFIDENCE_THRESHOLD,
    dedupe_ml_alert,
    rate_limit_ml_alert,
)
from dashboard.live_capture import LivePacketCapture
from dashboard.traffic_safety import (
    flow_filter_reason,
    flow_is_allowed,
    is_impossible_network_label,
    parse_demo_hosts,
    parse_networks,
)
from data.ood import load_ood_guard
from data.preprocessing import load_scaler, scale
from models.lightgbm_model import LightGBMDetector


def is_guarded_attack(
    label: int,
    confidence: float,
    out_of_distribution: bool,
    impossible_label: bool,
    deduplicated: bool,
    rate_limited: bool,
) -> bool:
    return bool(
        label > 0
        and confidence >= LOW_CONFIDENCE_THRESHOLD
        and not out_of_distribution
        and not impossible_label
        and not deduplicated
        and not rate_limited
    )


def _json_ready_records(records, rule_records):
    return {"flows": list(records), "rule_alerts": list(rule_records)}


def calibration_filter_settings(
    *, stress: bool, drop_public: bool, demo_hosts_only: bool
) -> tuple[bool, bool]:
    if stress:
        return False, False
    return drop_public, demo_hosts_only


def flush_open_capture(capture, record_flows, record_rule_alerts):
    record_flows(capture.poll_completed())
    record_rule_alerts(capture.poll_rule_alerts())
    capture.flush_flows()
    record_flows(capture.poll_completed())
    record_rule_alerts(capture.poll_rule_alerts())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture presumed-benign laptop traffic and report IDS predictions"
    )
    parser.add_argument("--minutes", type=float, default=5.0)
    parser.add_argument("--interface", default=None)
    parser.add_argument("--flow-timeout", type=float, default=60.0)
    parser.add_argument("--minimum-flows", type=int, default=50)
    parser.add_argument("--bpf-filter", default=LIVE_CAPTURE_BPF)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--stress",
        action="store_true",
        help=(
            "Measurement-only run: disable public-endpoint dropping and "
            "demo-host-only filtering for this calibration process."
        ),
    )
    parser.add_argument(
        "--include-features", action="store_true",
        help="Include raw 78-feature vectors in the report",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.minutes <= 0 or args.flow_timeout <= 0 or args.minimum_flows < 1:
        raise SystemExit(
            "--minutes and --flow-timeout must be greater than zero, and "
            "--minimum-flows must be at least one"
        )

    drop_public, demo_hosts_only = calibration_filter_settings(
        stress=args.stress,
        drop_public=LIVE_CAPTURE_DROP_PUBLIC,
        demo_hosts_only=LIVE_DEMO_HOSTS_ONLY,
    )

    model = LightGBMDetector().load()
    scaler = load_scaler()
    ood_guard = load_ood_guard()
    allowlist = parse_networks(LIVE_CAPTURE_ALLOWLIST)
    denylist = parse_networks(LIVE_CAPTURE_DENYLIST)
    broadcast_networks = parse_networks(LIVE_CAPTURE_BROADCAST_CIDRS)
    demo_hosts = parse_demo_hosts(LIVE_DEMO_HOSTS)

    def address_filter(source_ip, dest_ip):
        return flow_is_allowed(
            source_ip,
            dest_ip,
            allowlist=allowlist,
            denylist=denylist,
            broadcast_networks=broadcast_networks,
            drop_public=drop_public,
            demo_only=demo_hosts_only,
            demo_hosts=demo_hosts,
        )

    def address_filter_reason(source_ip, dest_ip):
        return flow_filter_reason(
            source_ip,
            dest_ip,
            allowlist=allowlist,
            denylist=denylist,
            broadcast_networks=broadcast_networks,
            drop_public=drop_public,
            demo_only=demo_hosts_only,
            demo_hosts=demo_hosts,
        )

    capture = LivePacketCapture(
        args.interface,
        args.flow_timeout,
        bpf_filter=args.bpf_filter,
        address_filter=address_filter,
        address_filter_reason=address_filter_reason,
        source_ip_windows=LIVE_CAPTURE_SOURCE_IP_WINDOWS,
        source_window_packets=LIVE_SOURCE_WINDOW_PACKETS,
        source_window_seconds=LIVE_SOURCE_WINDOW_SECONDS,
        scan_distinct_hosts=LIVE_SCAN_DISTINCT_HOSTS,
        scan_distinct_ports=LIVE_SCAN_DISTINCT_PORTS,
        scan_window_seconds=LIVE_SCAN_WINDOW_SECONDS,
        promiscuous=LIVE_CAPTURE_PROMISCUOUS,
        scan_allowlist=allowlist,
    )
    capture.arp_allowlist = allowlist
    capture.arp_denylist = denylist
    capture.arp_broadcast_networks = broadcast_networks
    capture.arp_drop_public = drop_public
    capture.arp_demo_only = demo_hosts_only
    capture.arp_demo_hosts = demo_hosts
    capture.start()
    deadline = time.monotonic() + args.minutes * 60
    records = deque(maxlen=10_000)
    raw_class_counts = Counter()
    guarded_class_counts = Counter()
    rule_class_counts = Counter()
    rule_records = deque(maxlen=10_000)
    recent_ml_alerts = OrderedDict()
    recent_source_alerts = OrderedDict()
    raw_attacks = 0
    guarded_attacks = 0
    rule_alert_count = 0
    ood_count = 0
    total_flows = 0
    withheld_reason_counts = Counter()

    def record_flows(flows):
        nonlocal raw_attacks, guarded_attacks, ood_count, total_flows
        for flow in flows:
            source_ip, source_port = flow.forward_endpoint
            endpoints = list(flow.key[:2])
            dest_ip, dest_port = (
                endpoints[0]
                if endpoints[0] != flow.forward_endpoint
                else endpoints[1]
            )
            raw_features = flow.to_features()
            ood_score = ood_guard.score(raw_features)
            scaled = scale(raw_features.reshape(1, -1), scaler)[0]
            label, confidence, _ = model.predict_single(scaled)
            out_of_distribution = ood_score >= LIVE_OOD_THRESHOLD
            packet_rate = (
                flow.packet_count / (flow.last_seen - flow.first_seen)
                if flow.last_seen > flow.first_seen else 0.0
            )
            class_name = LABEL_MAP.get(int(label), str(label))
            impossible = is_impossible_network_label(
                int(label),
                is_ip_flow=True,
                protocol=flow.packets[0].protocol if flow.packets else None,
                src_port=source_port,
                dst_port=dest_port,
                packet_rate=packet_rate,
            )
            alert_for_limits = {
                "source_ip": source_ip,
                "label": int(label),
                "live_capture": True,
                "rule_alert": False,
            }
            deduplicated = dedupe_ml_alert(
                alert_for_limits, recent_ml_alerts, now=flow.last_seen
            )
            rate_limited = (
                False if deduplicated else rate_limit_ml_alert(
                    alert_for_limits, recent_source_alerts, now=flow.last_seen
                )
            )
            guarded_attack = is_guarded_attack(
                int(label),
                float(confidence),
                out_of_distribution,
                impossible,
                deduplicated,
                rate_limited,
            )
            withheld_reasons = []
            if out_of_distribution:
                withheld_reasons.append("out_of_distribution")
            if int(label) > 0:
                if confidence < LOW_CONFIDENCE_THRESHOLD:
                    withheld_reasons.append("low_confidence")
                if impossible:
                    withheld_reasons.append("semantic_rule")
                if deduplicated:
                    withheld_reasons.append("deduplication")
                elif rate_limited:
                    withheld_reasons.append("rate_limit")
            withheld_reason_counts.update(withheld_reasons)
            total_flows += 1
            raw_class_counts[class_name] += 1
            ood_count += int(out_of_distribution)
            if int(label) > 0:
                raw_attacks += 1
            if guarded_attack:
                guarded_attacks += 1
                guarded_class_counts[class_name] += 1
            row = {
                "timestamp": datetime.fromtimestamp(flow.last_seen).isoformat(),
                "source_ip": source_ip,
                "source_port": source_port,
                "dest_ip": dest_ip,
                "dest_port": dest_port,
                "raw_model_label": int(label),
                "raw_model_class": class_name,
                "confidence": float(confidence),
                "ood_score": ood_score,
                "ood": out_of_distribution,
                "impossible_label": impossible,
                "deduplicated": deduplicated,
                "rate_limited": rate_limited,
                "guarded_attack_alert": guarded_attack,
                "withheld_reasons": withheld_reasons,
                "packet_rate": packet_rate,
                "reason": ", ".join(withheld_reasons) or None,
                "guarded_class": (
                    "Unknown / Out-of-distribution"
                    if out_of_distribution else LABEL_MAP.get(int(label), str(label))
                ),
            }
            if args.include_features:
                from data.schema import FEATURE_NAMES
                row["raw_features"] = dict(zip(FEATURE_NAMES, raw_features.tolist()))
            records.append(row)

    def record_rule_alerts(alerts):
        nonlocal rule_alert_count
        for alert in alerts:
            rule_alert_count += 1
            rule_class_counts[alert["alert_type"]] += 1
            rule_records.append({
                "timestamp": alert["timestamp"],
                "source_ip": alert["source_ip"],
                "dest_ip": alert["dest_ip"],
                "alert_type": alert["alert_type"],
                "distinct_count": alert["distinct_count"],
                "window_seconds": alert["window_seconds"],
                "protocol_mix": alert["protocol_mix"],
                "confidence": None,
                "ood_score": None,
                "reason": alert.get("explanation", alert["alert_type"]),
            })

    try:
        while time.monotonic() < deadline and not capture.error:
            record_flows(capture.poll_completed())
            record_rule_alerts(capture.poll_rule_alerts())
            time.sleep(min(0.25, max(deadline - time.monotonic(), 0.01)))
    except KeyboardInterrupt:
        pass
    finally:
        capture.stop()
        if capture._thread is not None:
            capture._thread.join(timeout=2.0)
        if capture._thread is not None and capture._thread.is_alive():
            capture.error = capture.error or "Capture thread did not stop cleanly"
        else:
            flush_open_capture(capture, record_flows, record_rule_alerts)

    total = total_flows
    guarded_alerts = guarded_attacks + rule_alert_count
    raw_class_rates = {
        name: count / total for name, count in raw_class_counts.items()
        if name != "Normal" and total
    }
    guarded_class_rates = {
        name: count / total for name, count in guarded_class_counts.items()
        if total
    }
    packet_drop_reasons = {
        "allowlist_miss": capture.metrics["packets_dropped_allowlist_miss"],
        "denylist": capture.metrics["packets_dropped_denylist"],
        "broadcast": capture.metrics["packets_dropped_broadcast"],
        "demo_hosts_only": capture.metrics["packets_dropped_demo_hosts"],
        "public": capture.metrics["packets_dropped_public"],
        "multicast": capture.metrics["packets_dropped_multicast"],
        "link_local": capture.metrics["packets_dropped_link_local"],
        "bpf": capture.metrics["packets_dropped_bpf"],
        "invalid_address": capture.metrics["packets_dropped_invalid_address"],
        "non_ip": capture.metrics["packets_dropped_non_ip"],
        "processing_error": capture.metrics["packets_dropped_processing_error"],
        "other_filter": capture.metrics["packets_dropped_filter_other"],
    }
    packet_drops = sum(packet_drop_reasons.values())
    packet_accounting_matches = (
        packet_drops
        == capture.metrics["packets_captured"] - capture.metrics["packets_accepted"]
    )
    production_capture_ready = (
        capture.metrics["packets_captured"] > 0
        and capture.error is None
        and packet_accounting_matches
    )
    enough_stress_flows = total >= args.minimum_flows
    stress_ready = (
        enough_stress_flows
        and guarded_alerts == 0
        and capture.error is None
        and packet_accounting_matches
    )
    demo_ready = stress_ready if args.stress else production_capture_ready
    generated_at = datetime.now(timezone.utc).isoformat()
    mode = "stress" if args.stress else "production"
    output = args.output or REPORT_DIR / (
        f"benign_{mode}_calibration_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    report = {
        "created_at": generated_at,
        "baseline_mode": mode,
        "measurement_mode": (
            "stress measurement only; not a production setting"
            if args.stress else "production settings"
        ),
        "stress_filter_overrides": (
            {
                "XAI_IDS_DROP_PUBLIC": "false",
                "XAI_IDS_DEMO_HOSTS_ONLY": "false",
            }
            if args.stress else {}
        ),
        "effective_drop_public": drop_public,
        "effective_demo_hosts_only": demo_hosts_only,
        "capture_error": capture.error,
        "interface": capture.interface,
        "requested_minutes": args.minutes,
        "flow_timeout_seconds": args.flow_timeout,
        "minimum_flows": args.minimum_flows,
        "bpf_filter": args.bpf_filter,
        "flow_count": total,
        "packets_captured": capture.metrics["packets_captured"],
        "packets_accepted": capture.metrics["packets_accepted"],
        "ip_packets_passed_filters": capture.metrics["ip_packets_passed_filters"],
        "arp_packets_seen": capture.metrics["arp_packets_seen"],
        "flows_built": capture.metrics["ip_flows_built"],
        "packets_dropped_by_filter": packet_drop_reasons,
        "packet_accounting_matches": packet_accounting_matches,
        "packet_accounting": {
            "captured_minus_accepted": (
                capture.metrics["packets_captured"] - capture.metrics["packets_accepted"]
            ),
            "sum_of_drop_reasons": packet_drops,
            "matches": packet_accounting_matches,
            "scope": (
                "Scapy callback-visible packets only; kernel/BPF-rejected packets "
                "are not observable here"
            ),
        },
        "flows_withheld_by_reason": dict(withheld_reason_counts),
        "retained_flow_records": len(records),
        "flow_records_truncated": total > len(records),
        "assumption": "Captured flows are presumed benign; verify the capture window before interpreting rates.",
        "raw_model_false_positive_rate": raw_attacks / total if total else None,
        "raw_model_attack_predictions": raw_attacks,
        "guarded_attack_alert_rate": guarded_alerts / total if total else None,
        "guarded_attack_alerts": guarded_alerts,
        "guarded_model_attack_alerts": guarded_attacks,
        "rule_alert_count": rule_alert_count,
        "rule_alert_class_counts": dict(rule_class_counts),
        "retained_rule_alert_records": len(rule_records),
        "ood_flow_count": ood_count,
        "ood_flow_fraction": ood_count / total if total else None,
        "raw_class_counts": dict(raw_class_counts),
        "raw_per_class_false_positive_rates": raw_class_rates,
        "ml_attack_alerts_by_class": dict(guarded_class_counts),
        "ml_attack_alert_count": guarded_attacks,
        "shown_rule_alert_count": rule_alert_count,
        "guarded_attack_class_counts": dict(guarded_class_counts),
        "guarded_per_class_false_positive_rates": guarded_class_rates,
        "production_capture_ready": production_capture_ready,
        "production_verdict": (
            "capture_working" if production_capture_ready else "capture_failed"
        ),
        "stress_flow_count_sufficient": enough_stress_flows,
        "stress_ready": stress_ready,
        "stress_verdict": (
            "inconclusive" if args.stress and not enough_stress_flows
            else "pass" if args.stress and stress_ready
            else "fail" if args.stress
            else "not_applicable"
        ),
        "demo_ready": demo_ready,
        "training_note": (
            "No retraining was performed. Adding vetted laptop samples as an extra "
            "benign class is a separate, manual training decision."
        ),
    }
    report.update(_json_ready_records(records, rule_records))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        key: value for key, value in report.items()
        if key not in {"flows", "rule_alerts"}
    }, indent=2))
    print(f"Full report: {output}")
    if capture.error:
        raise SystemExit(capture.error)
    if args.stress and not enough_stress_flows:
        raise SystemExit(
            f"Stress baseline inconclusive: {total} flows built; "
            f"{args.minimum_flows} required."
        )
    if args.stress and guarded_alerts:
        raise SystemExit(
            "Stress baseline failed: an ML attack-class or rule alert passed "
            "the live confidence, OOD, semantic, and rate filters."
        )
    if not args.stress and not production_capture_ready:
        raise SystemExit(
            "Production baseline failed: no packets captured or capture failed."
        )


if __name__ == "__main__":
    main()