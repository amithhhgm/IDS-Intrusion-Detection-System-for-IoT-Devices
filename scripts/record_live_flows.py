"""Record filtered live flows into labelled parquet files.

This uses the same packet capture, endpoint filters, flow assembler, and
78-feature extractor as the dashboard. It never requires elevated privileges
itself; capture permission must already be available to the invoking process.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    LIVE_CAPTURE_ALLOWLIST,
    LIVE_CAPTURE_BPF,
    LIVE_CAPTURE_BROADCAST_CIDRS,
    LIVE_CAPTURE_DENYLIST,
    LIVE_CAPTURE_DROP_PUBLIC,
    LIVE_CAPTURE_PROMISCUOUS,
    LIVE_DEMO_HOSTS,
    LIVE_DEMO_HOSTS_ONLY,
    LIVE_IOT_DEVICE_IPS,
    LIVE_MONITOR_IP,
)
from dashboard.live_capture import LivePacketCapture, detect_interface  # noqa: E402
from dashboard.network_config import resolve_network  # noqa: E402
from dashboard.traffic_safety import (  # noqa: E402
    combine_host_networks,
    effective_capture_allowlist,
    flow_filter_reason,
    parse_demo_hosts,
    parse_iot_device_ips,
    parse_networks,
)
from data.schema import FEATURE_NAMES  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="Benign", help="Class name written to parquet")
    parser.add_argument("--duration", type=float, required=True, help="Capture duration in seconds")
    parser.add_argument("--attacker-ip", help="Only record flows whose source IP is this address")
    parser.add_argument("--benign", action="store_true", help="Record normal traffic without a source filter")
    parser.add_argument("--interface", default=None, help="Capture interface; defaults to the configured route")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "live_flows")
    return parser.parse_args(argv)


def _flow_row(flow, label: str) -> dict:
    row = {name: float(value) for name, value in zip(FEATURE_NAMES, flow.to_features())}
    row.update(
        {
            "label": label,
            "timestamp": datetime.fromtimestamp(
                flow.last_seen, timezone.utc
            ).isoformat(timespec="milliseconds"),
            "first_seen": datetime.fromtimestamp(
                flow.first_seen, timezone.utc
            ).isoformat(timespec="milliseconds"),
            "last_seen": datetime.fromtimestamp(
                flow.last_seen, timezone.utc
            ).isoformat(timespec="milliseconds"),
            "source_ip": flow.forward_endpoint[0],
        }
    )
    return row


def append_flows(rows: list[dict], output_path: Path) -> int:
    if not rows:
        return 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if output_path.exists():
        frame = pd.concat([pd.read_parquet(output_path), frame], ignore_index=True)
    frame.to_parquet(output_path, index=False)
    return len(rows)


def build_capture(interface: str, attacker_ip: str | None) -> LivePacketCapture:
    network = resolve_network(
        interface,
        LIVE_MONITOR_IP,
        LIVE_CAPTURE_ALLOWLIST,
        LIVE_DEMO_HOSTS,
        attacker_ip or "",
    )
    configured_iot = parse_iot_device_ips(LIVE_IOT_DEVICE_IPS)
    demo_hosts = combine_host_networks(
        configured_iot,
        parse_demo_hosts(LIVE_DEMO_HOSTS),
        parse_demo_hosts(network.monitor_ip) if network.monitor_ip else (),
    )
    allowlist = effective_capture_allowlist(
        network.allowlist,
        network.interface_network,
        demo_hosts_only=LIVE_DEMO_HOSTS_ONLY,
        demo_hosts=demo_hosts,
    )
    denylist = parse_networks(LIVE_CAPTURE_DENYLIST)
    broadcasts = parse_networks(LIVE_CAPTURE_BROADCAST_CIDRS)

    def address_filter(source: str, destination: str) -> bool:
        return flow_filter_reason(
            source,
            destination,
            allowlist=allowlist,
            denylist=denylist,
            broadcast_networks=broadcasts,
            drop_public=LIVE_CAPTURE_DROP_PUBLIC,
            demo_only=LIVE_DEMO_HOSTS_ONLY,
            demo_hosts=demo_hosts,
        ) is None

    capture = LivePacketCapture(
        interface=interface,
        bpf_filter=LIVE_CAPTURE_BPF,
        address_filter=address_filter,
        promiscuous=LIVE_CAPTURE_PROMISCUOUS,
        scan_allowlist=allowlist,
        protected_targets=configured_iot,
        excluded_ips=(network.gateway_ip,) if network.gateway_ip else (),
        local_addresses=(network.monitor_ip,) if network.monitor_ip else (),
        session_id="live-flow-recorder",
    )
    capture.arp_allowlist = allowlist
    capture.arp_denylist = denylist
    capture.arp_broadcast_networks = broadcasts
    capture.arp_drop_public = LIVE_CAPTURE_DROP_PUBLIC
    capture.arp_demo_only = LIVE_DEMO_HOSTS_ONLY
    capture.arp_demo_hosts = demo_hosts
    return capture


def record_live_flows(args: argparse.Namespace) -> int:
    if args.duration <= 0:
        raise ValueError("--duration must be greater than zero")
    if not args.benign and not args.attacker_ip:
        raise ValueError("--attacker-ip is required unless --benign is set")
    interface = args.interface or detect_interface()
    capture = build_capture(interface, None if args.benign else args.attacker_ip)
    capture.start()
    if not capture.running:
        raise RuntimeError(capture.error or "capture did not start")
    rows: list[dict] = []
    deadline = time.monotonic() + args.duration
    try:
        while time.monotonic() < deadline:
            for flow in capture.poll_completed():
                if args.benign or flow.forward_endpoint[0] == args.attacker_ip:
                    rows.append(_flow_row(flow, args.label))
            time.sleep(0.25)
    finally:
        capture.stop()
        capture.flush_flows()
        for flow in capture.poll_completed():
            if args.benign or flow.forward_endpoint[0] == args.attacker_ip:
                rows.append(_flow_row(flow, args.label))
    output_path = args.output_dir / f"{args.label}.parquet"
    count = append_flows(rows, output_path)
    print(f"Recorded {count} flows to {output_path}")
    return count


def main() -> int:
    return record_live_flows(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
