"""Capture benign live traffic and report raw-model false positives."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, OrderedDict, deque
from datetime import datetime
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture presumed-benign laptop traffic and report IDS predictions"
    )
    parser.add_argument("--minutes", type=float, default=5.0)
    parser.add_argument("--interface", default=None)
    parser.add_argument("--flow-timeout", type=float, default=60.0)
    parser.add_argument("--bpf-filter", default=LIVE_CAPTURE_BPF)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--include-features", action="store_true",
        help="Include raw 78-feature vectors in the report",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.minutes <= 0 or args.flow_timeout <= 0:
        raise SystemExit("--minutes and --flow-timeout must be greater than zero")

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
            drop_public=LIVE_CAPTURE_DROP_PUBLIC,
            demo_only=LIVE_DEMO_HOSTS_ONLY,
            demo_hosts=demo_hosts,
        )

    capture = LivePacketCapture(
        args.interface,
        args.flow_timeout,
        bpf_filter=args.bpf_filter,
        address_filter=address_filter,
        source_ip_windows=LIVE_CAPTURE_SOURCE_IP_WINDOWS,
        source_window_packets=LIVE_SOURCE_WINDOW_PACKETS,
        source_window_seconds=LIVE_SOURCE_WINDOW_SECONDS,
        scan_distinct_hosts=LIVE_SCAN_DISTINCT_HOSTS,
        scan_distinct_ports=LIVE_SCAN_DISTINCT_PORTS,
        scan_window_seconds=LIVE_SCAN_WINDOW_SECONDS,
        promiscuous=LIVE_CAPTURE_PROMISCUOUS,
    )
    capture.arp_allowlist = allowlist
    capture.arp_denylist = denylist
    capture.arp_broadcast_networks = broadcast_networks
    capture.arp_drop_public = LIVE_CAPTURE_DROP_PUBLIC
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
                "packet_rate": packet_rate,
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
                key: alert[key]
                for key in (
                    "timestamp", "source_ip", "dest_ip", "alert_type",
                    "distinct_count", "window_seconds", "protocol_mix",
                )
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
        record_flows(capture.poll_completed())
        record_rule_alerts(capture.poll_rule_alerts())
        record_flows(capture.assembler.expire(now=time.time() + args.flow_timeout + 1))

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
    demo_ready = total > 0 and guarded_alerts == 0
    output = args.output or REPORT_DIR / (
        f"benign_calibration_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    report = {
        "capture_error": capture.error,
        "interface": capture.interface,
        "requested_minutes": args.minutes,
        "flow_timeout_seconds": args.flow_timeout,
        "bpf_filter": args.bpf_filter,
        "flow_count": total,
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
        "guarded_attack_class_counts": dict(guarded_class_counts),
        "guarded_per_class_false_positive_rates": guarded_class_rates,
        "demo_ready": demo_ready,
        "training_note": (
            "No retraining was performed. Adding vetted laptop samples as an extra "
            "benign class is a separate, manual training decision."
        ),
        "flows": records,
        "rule_alerts": rule_records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        key: value for key, value in report.items()
        if key not in {"flows", "rule_alerts"}
    }, indent=2))
    print(f"Full report: {output}")
    if capture.error:
        raise SystemExit(capture.error)
    if not demo_ready:
        raise SystemExit(
            "Benign baseline not demo-ready: capture no flows or at least one "
            "attack alert passed the live confidence, OOD, semantic, and rate filters."
        )


if __name__ == "__main__":
    main()