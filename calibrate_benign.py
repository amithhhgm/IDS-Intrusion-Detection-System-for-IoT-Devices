"""Capture benign live traffic and report raw-model false positives."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from config import (
    LABEL_MAP, LIVE_CAPTURE_ALLOWLIST, LIVE_CAPTURE_BPF,
    LIVE_CAPTURE_BROADCAST_CIDRS, LIVE_CAPTURE_DENYLIST,
    LIVE_CAPTURE_DROP_PUBLIC, LIVE_OOD_THRESHOLD, REPORT_DIR,
)
from dashboard.live_capture import LivePacketCapture
from dashboard.traffic_safety import flow_is_allowed, parse_networks
from data.ood import load_ood_guard
from data.preprocessing import load_scaler, scale
from models.lightgbm_model import LightGBMDetector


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

    def address_filter(source_ip, dest_ip):
        return flow_is_allowed(
            source_ip,
            dest_ip,
            allowlist=allowlist,
            denylist=denylist,
            broadcast_networks=broadcast_networks,
            drop_public=LIVE_CAPTURE_DROP_PUBLIC,
        )

    capture = LivePacketCapture(
        args.interface,
        args.flow_timeout,
        bpf_filter=args.bpf_filter,
        address_filter=address_filter,
    )
    capture.start()
    deadline = time.monotonic() + args.minutes * 60
    records = []

    def record_flows(flows):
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
            row = {
                "timestamp": datetime.fromtimestamp(flow.last_seen).isoformat(),
                "source_ip": source_ip,
                "source_port": source_port,
                "dest_ip": dest_ip,
                "dest_port": dest_port,
                "raw_model_label": int(label),
                "raw_model_class": LABEL_MAP.get(int(label), str(label)),
                "confidence": float(confidence),
                "ood_score": ood_score,
                "ood": out_of_distribution,
                "guarded_class": (
                    "Unknown / Out-of-distribution"
                    if out_of_distribution else LABEL_MAP.get(int(label), str(label))
                ),
            }
            if args.include_features:
                from data.schema import FEATURE_NAMES
                row["raw_features"] = dict(zip(FEATURE_NAMES, raw_features.tolist()))
            records.append(row)

    try:
        while time.monotonic() < deadline and not capture.error:
            record_flows(capture.poll_completed())
            time.sleep(min(0.25, max(deadline - time.monotonic(), 0.01)))
    except KeyboardInterrupt:
        pass
    finally:
        capture.stop()
        if capture._thread is not None:
            capture._thread.join(timeout=2.0)
        record_flows(capture.poll_completed())
        record_flows(capture.assembler.expire(now=time.time() + args.flow_timeout + 1))

    raw_attacks = sum(row["raw_model_label"] > 0 for row in records)
    guarded_attacks = sum(
        row["raw_model_label"] > 0 and not row["ood"] for row in records
    )
    ood_count = sum(row["ood"] for row in records)
    total = len(records)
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
        "assumption": "Captured flows are presumed benign; verify the capture window before interpreting rates.",
        "raw_model_false_positive_rate": raw_attacks / total if total else None,
        "raw_model_attack_predictions": raw_attacks,
        "guarded_attack_alert_rate": guarded_attacks / total if total else None,
        "guarded_attack_alerts": guarded_attacks,
        "ood_flow_count": ood_count,
        "ood_flow_fraction": ood_count / total if total else None,
        "raw_class_counts": dict(Counter(row["raw_model_class"] for row in records)),
        "training_note": (
            "No retraining was performed. Adding vetted laptop samples as an extra "
            "benign class is a separate, manual training decision."
        ),
        "flows": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "flows"}, indent=2))
    print(f"Full report: {output}")
    if capture.error:
        raise SystemExit(capture.error)


if __name__ == "__main__":
    main()