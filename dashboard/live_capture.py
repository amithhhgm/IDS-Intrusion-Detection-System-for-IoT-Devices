"""Live packet capture, bidirectional flow reconstruction, and 78-feature extraction.

Scapy captures packets only when the process has packet-capture privileges. The
feature extractor deliberately documents where live traffic cannot reproduce
CICFlowMeter values exactly; those fields use conservative approximations or
zero when the information is not observable from a passive capture.
"""

from __future__ import annotations

import ipaddress
import logging
import math
import socket
import subprocess
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from data.schema import FEATURE_NAMES

logger = logging.getLogger(__name__)


@dataclass
class PacketRecord:
    timestamp: float
    length: int
    payload_length: int
    src: str
    dst: str
    src_port: int
    dst_port: int
    protocol: int
    header_length: int
    flags: set[str] = field(default_factory=set)
    payload: bytes = b""


@dataclass
class Flow:
    key: tuple
    first_seen: float
    last_seen: float
    forward_endpoint: tuple[str, int]
    packets: list[PacketRecord] = field(default_factory=list)
    direction_source_ip: Optional[str] = None
    last_peer_endpoint: Optional[tuple[str, int]] = None

    def add(self, packet: PacketRecord) -> None:
        self.packets.append(packet)
        self.last_seen = packet.timestamp
        if self.direction_source_ip is not None:
            self.last_peer_endpoint = (
                (packet.dst, packet.dst_port)
                if packet.src == self.direction_source_ip
                else (packet.src, packet.src_port)
            )

    @property
    def packet_count(self) -> int:
        return len(self.packets)

    def to_features(self) -> np.ndarray:
        """Return the raw 78-feature vector expected by the trained model.

        Exact from packet capture: flow duration, packet/byte counts and lengths,
        inter-arrival timing, TCP flags, protocol, ports, and payload entropy.
        Approximate: active/idle and burst fields use observed packet timing;
        service_type is unknown without payload inspection; retransmission_ratio
        is zero because passive capture cannot reliably identify retransmits;
        window/segment fields use TCP header values when present and zero for
        protocols that do not expose them.
        """
        packets = self.packets
        if self.direction_source_ip is None:
            forward = [p for p in packets if (p.src, p.src_port) == self.forward_endpoint]
            backward = [p for p in packets if (p.src, p.src_port) != self.forward_endpoint]
        else:
            forward = [p for p in packets if p.src == self.direction_source_ip]
            backward = [p for p in packets if p.src != self.direction_source_ip]
        all_lengths = np.array([p.length for p in packets], dtype=np.float64)
        f_lengths = np.array([p.length for p in forward], dtype=np.float64)
        b_lengths = np.array([p.length for p in backward], dtype=np.float64)
        timestamps = np.array([p.timestamp for p in packets], dtype=np.float64)
        iats = np.diff(timestamps) if len(timestamps) > 1 else np.array([], dtype=np.float64)
        f_times = np.array([p.timestamp for p in forward], dtype=np.float64)
        b_times = np.array([p.timestamp for p in backward], dtype=np.float64)
        f_iats = np.diff(f_times) if len(f_times) > 1 else np.array([], dtype=np.float64)
        b_iats = np.diff(b_times) if len(b_times) > 1 else np.array([], dtype=np.float64)
        duration = max(self.last_seen - self.first_seen, 0.0)
        total_bytes = float(all_lengths.sum())
        protocol = packets[0].protocol if packets else 0

        values = {name: 0.0 for name in FEATURE_NAMES}
        values.update({
            "flow_duration": duration,
            "total_fwd_packets": len(forward),
            "total_bwd_packets": len(backward),
            "total_length_fwd_packets": float(f_lengths.sum()) if len(f_lengths) else 0.0,
            "total_length_bwd_packets": float(b_lengths.sum()) if len(b_lengths) else 0.0,
            "fwd_packet_length_max": _stat(f_lengths, np.max),
            "fwd_packet_length_min": _stat(f_lengths, np.min),
            "fwd_packet_length_mean": _stat(f_lengths, np.mean),
            "fwd_packet_length_std": _stat(f_lengths, np.std),
            "bwd_packet_length_max": _stat(b_lengths, np.max),
            "bwd_packet_length_min": _stat(b_lengths, np.min),
            "bwd_packet_length_mean": _stat(b_lengths, np.mean),
            "bwd_packet_length_std": _stat(b_lengths, np.std),
            "flow_bytes_per_sec": total_bytes / duration if duration else 0.0,
            "flow_packets_per_sec": len(packets) / duration if duration else 0.0,
            "flow_iat_mean": _stat(iats, np.mean),
            "flow_iat_std": _stat(iats, np.std),
            "flow_iat_max": _stat(iats, np.max),
            "flow_iat_min": _stat(iats, np.min),
            "fwd_iat_total": float(f_times[-1] - f_times[0]) if len(f_times) > 1 else 0.0,
            "bwd_iat_total": float(b_times[-1] - b_times[0]) if len(b_times) > 1 else 0.0,
            "byte_ratio_fwd_bwd": float(f_lengths.sum() / b_lengths.sum()) if len(b_lengths) and b_lengths.sum() else 0.0,
            "fwd_packets_per_sec": len(forward) / duration if duration else 0.0,
            "bwd_packets_per_sec": len(backward) / duration if duration else 0.0,
            "min_packet_length": _stat(all_lengths, np.min),
            "max_packet_length": _stat(all_lengths, np.max),
            "packet_length_mean": _stat(all_lengths, np.mean),
            "packet_length_std": _stat(all_lengths, np.std),
            "packet_length_variance": _stat(all_lengths, np.var),
            "fwd_iat_mean": _stat(f_iats, np.mean),
            "fwd_iat_std": _stat(f_iats, np.std),
            "fwd_iat_max": _stat(f_iats, np.max),
            "fwd_iat_min": _stat(f_iats, np.min),
            "bwd_iat_mean": _stat(b_iats, np.mean),
            "down_up_ratio": len(backward) / len(forward) if forward else 0.0,
            "avg_packet_size": total_bytes / len(packets) if packets else 0.0,
            "avg_fwd_segment_size": float(f_lengths.mean()) if len(f_lengths) else 0.0,
            "avg_bwd_segment_size": float(b_lengths.mean()) if len(b_lengths) else 0.0,
            "subflow_fwd_packets": len(forward),
            "subflow_fwd_bytes": float(f_lengths.sum()) if len(f_lengths) else 0.0,
            "subflow_bwd_packets": len(backward),
            "subflow_bwd_bytes": float(b_lengths.sum()) if len(b_lengths) else 0.0,
            "connection_duration": duration,
            "burst_packet_rate": len(packets) / duration if duration else 0.0,
            "inter_burst_gap": _stat(iats, np.mean),
            "protocol_type": protocol,
            "payload_entropy": _entropy(b"".join(p.payload for p in packets)),
        })
        for packet in packets:
            for flag in packet.flags:
                field_name = f"{flag}_flag_count"
                if field_name in values:
                    values[field_name] += 1
        if packets:
            values["fwd_header_length"] = float(np.mean([p.header_length for p in forward])) if forward else 0.0
            values["bwd_header_length"] = float(np.mean([p.header_length for p in backward])) if backward else 0.0
            values["fwd_header_length_1"] = values["fwd_header_length"]
        # TCP window sizes and active/idle timings are unavailable in a uniform
        # packet abstraction; the zero defaults are intentional approximations.
        return np.nan_to_num(np.array([values[name] for name in FEATURE_NAMES], dtype=np.float32))


def _stat(values: np.ndarray, operation) -> float:
    return float(operation(values)) if len(values) else 0.0


def _entropy(payload: bytes) -> float:
    if not payload:
        return 0.0
    counts = np.bincount(np.frombuffer(payload, dtype=np.uint8), minlength=256)
    probabilities = counts[counts > 0] / len(payload)
    return float(-(probabilities * np.log2(probabilities)).sum())


def packet_to_record(packet: Any, timestamp: Optional[float] = None) -> Optional[PacketRecord]:
    """Convert an IPv4/IPv6 Scapy packet into the capture-neutral record."""
    from scapy.layers.inet import IP, TCP, UDP
    from scapy.layers.inet6 import IPv6

    ip = packet.getlayer(IP) or packet.getlayer(IPv6)
    if ip is None:
        return None
    transport = packet.getlayer(TCP) or packet.getlayer(UDP)
    protocol = int(ip.proto)
    src_port = int(getattr(transport, "sport", 0))
    dst_port = int(getattr(transport, "dport", 0))
    header_length = int(getattr(ip, "ihl", 5) or 5) * 4
    flags: set[str] = set()
    if transport is not None and hasattr(transport, "flags"):
        flag_names = {"F": "fin", "S": "syn", "R": "rst", "P": "psh", "A": "ack", "U": "urg", "E": "ece", "C": "cwe"}
        flags = {name for token, name in flag_names.items() if token in str(transport.flags)}
        header_length += int(getattr(transport, "dataofs", 5) or 5) * 4
    raw_payload = bytes(getattr(transport, "payload", b"")) if transport is not None else b""
    return PacketRecord(
        timestamp=float(timestamp if timestamp is not None else getattr(packet, "time", time.time())),
        length=len(packet), payload_length=len(raw_payload), src=str(ip.src), dst=str(ip.dst),
        src_port=src_port, dst_port=dst_port, protocol=protocol,
        header_length=header_length, flags=flags, payload=raw_payload,
    )


class FlowAssembler:
    """Group packets into bidirectional five-tuple flows and expire idle flows."""

    def __init__(self, flow_timeout: float = 60.0):
        self.flow_timeout = flow_timeout
        self.flows: dict[tuple, Flow] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(packet: PacketRecord) -> tuple:
        endpoints = sorted(((packet.src, packet.src_port), (packet.dst, packet.dst_port)))
        return endpoints[0], endpoints[1], packet.protocol

    def add_packet(self, packet: PacketRecord) -> list[Flow]:
        completed = []
        with self._lock:
            completed.extend(self._expire_locked(packet.timestamp))
            key = self._key(packet)
            flow = self.flows.get(key)
            if flow is None:
                flow = Flow(key, packet.timestamp, packet.timestamp, (packet.src, packet.src_port))
                self.flows[key] = flow
            flow.add(packet)
        return completed

    def expire(self, now: Optional[float] = None) -> list[Flow]:
        with self._lock:
            return self._expire_locked(now if now is not None else time.time())

    def _expire_locked(self, now: float) -> list[Flow]:
        expired = [flow for flow in self.flows.values() if now - flow.last_seen >= self.flow_timeout]
        for flow in expired:
            self.flows.pop(flow.key, None)
        return expired


class SourceIPWindowAssembler:
    """Group packets by source IP until a packet-count or time limit is reached."""

    def __init__(self, max_packets: int = 10, window_seconds: float = 2.0):
        if max_packets < 1:
            raise ValueError("max_packets must be at least 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be greater than 0")
        self.max_packets = max_packets
        self.window_seconds = window_seconds
        self.windows: dict[str, Flow] = {}
        self._lock = threading.Lock()

    def add_packet(self, packet: PacketRecord) -> list[Flow]:
        completed = []
        with self._lock:
            completed.extend(self._expire_locked(packet.timestamp))
            flow = self.windows.get(packet.src)
            if flow is None:
                peer = (packet.dst, packet.dst_port)
                flow = Flow(
                    key=((packet.src, 0), peer, packet.protocol),
                    first_seen=packet.timestamp,
                    last_seen=packet.timestamp,
                    forward_endpoint=(packet.src, 0),
                    direction_source_ip=packet.src,
                )
                self.windows[packet.src] = flow
            flow.add(packet)
            flow.key = (
                flow.forward_endpoint,
                flow.last_peer_endpoint,
                packet.protocol,
            )
            if flow.packet_count >= self.max_packets:
                completed.append(self.windows.pop(packet.src))
        return completed

    def expire(self, now: Optional[float] = None) -> list[Flow]:
        with self._lock:
            return self._expire_locked(now if now is not None else time.time())

    def _expire_locked(self, now: float) -> list[Flow]:
        expired = [
            flow for flow in self.windows.values()
            if now - flow.first_seen >= self.window_seconds
        ]
        for flow in expired:
            self.windows.pop(flow.direction_source_ip, None)
        return expired


class ScanHeuristic:
    """Rule-based host-discovery and port-scan counters, separate from ML."""

    PROTOCOL_NAMES = {1: "ICMP", 6: "TCP", 17: "UDP", 58: "ICMPv6"}

    def __init__(
        self,
        distinct_hosts: int = 5,
        distinct_ports: int = 10,
        window_seconds: float = 2.0,
    ):
        if distinct_hosts < 1 or distinct_ports < 1:
            raise ValueError("scan thresholds must be at least 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be greater than 0")
        self.distinct_hosts = distinct_hosts
        self.distinct_ports = distinct_ports
        self.window_seconds = window_seconds
        self._packets: dict[str, deque[PacketRecord]] = defaultdict(deque)
        self._last_alert: dict[str, float] = {}
        self._arp_targets: dict[tuple[str, str], deque[tuple[float, str]]] = defaultdict(deque)
        self._last_arp_alert: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def process(self, packet: PacketRecord) -> Optional[dict]:
        """Observe one already-filtered packet and return a rule alert if due."""
        with self._lock:
            cutoff = packet.timestamp - self.window_seconds
            self._prune_locked(cutoff)
            packets = self._packets[packet.src]
            packets.append(packet)

            hosts = {item.dst for item in packets if item.dst != packet.src}
            ports_by_host: dict[str, set[int]] = defaultdict(set)
            for item in packets:
                if item.protocol in (6, 17) and item.dst_port > 0:
                    ports_by_host[item.dst].add(item.dst_port)

            alert_type = None
            destination = "multiple hosts"
            count = len(hosts)
            if count >= self.distinct_hosts:
                alert_type = "Possible host discovery (rule-based)"
            else:
                scanned_host, host_ports = max(
                    ports_by_host.items(), key=lambda entry: len(entry[1]), default=(None, set())
                )
                if len(host_ports) >= self.distinct_ports:
                    alert_type = "Possible port scan (rule-based)"
                    destination = scanned_host
                    count = len(host_ports)

            last_alert = self._last_alert.get(packet.src)
            if alert_type is None or (
                last_alert is not None
                and packet.timestamp - last_alert < self.window_seconds
            ):
                return None

            self._last_alert[packet.src] = packet.timestamp
            protocols = sorted({
                self.PROTOCOL_NAMES.get(item.protocol, f"IP protocol {item.protocol}")
                for item in packets
            })
            protocol_mix = ", ".join(protocols)
            if alert_type.startswith("Possible host discovery"):
                explanation = (
                    f"Source {packet.src} contacted {count} distinct destination IPs "
                    f"within {self.window_seconds:g} s. Protocol mix: {protocol_mix}. "
                    "No block recommendation."
                )
            else:
                explanation = (
                    f"Source {packet.src} contacted {count} distinct destination ports "
                    f"on {destination} within {self.window_seconds:g} s. "
                    f"Protocol mix: {protocol_mix}. No block recommendation."
                )
            return {
                "timestamp": packet.timestamp,
                "source_ip": packet.src,
                "dest_ip": destination,
                "alert_type": alert_type,
                "distinct_count": count,
                "window_seconds": self.window_seconds,
                "protocol_mix": protocol_mix,
                "explanation": explanation,
            }

    def process_arp_request(self, sender_ip: str, sender_mac: str, target_ip: str, timestamp: float) -> Optional[dict]:
        """Detect an ARP who-has sweep from a sender over a sliding window."""
        with self._lock:
            cutoff = timestamp - self.window_seconds
            self._prune_locked(cutoff)
            key = (sender_ip, sender_mac)
            targets = self._arp_targets[key]
            targets.append((timestamp, target_ip))
            while targets and targets[0][0] < cutoff:
                targets.popleft()
            distinct_targets = {target for _, target in targets}
            if len(distinct_targets) < self.distinct_hosts:
                return None
            last_alert = self._last_arp_alert.get(key)
            if last_alert is not None and timestamp - last_alert < self.window_seconds:
                return None
            self._last_arp_alert[key] = timestamp
            explanation = (
                f"Sender {sender_ip} ({sender_mac}) queried {len(distinct_targets)} distinct target IPs "
                f"with ARP who-has requests within {self.window_seconds:g} s. "
                "No block recommendation."
            )
            return {
                "timestamp": timestamp,
                "source_ip": sender_ip,
                "dest_ip": sender_mac,
                "alert_type": "Possible host discovery (rule-based, ARP sweep)",
                "distinct_count": len(distinct_targets),
                "window_seconds": self.window_seconds,
                "protocol_mix": "ARP",
                "explanation": explanation,
            }

    def _prune_locked(self, cutoff: float) -> None:
        for source_ip, packets in list(self._packets.items()):
            while packets and packets[0].timestamp < cutoff:
                packets.popleft()
            if not packets:
                self._packets.pop(source_ip, None)
        for source_ip, timestamp in list(self._last_alert.items()):
            if timestamp < cutoff:
                self._last_alert.pop(source_ip, None)
        for sender_key, entries in list(self._arp_targets.items()):
            while entries and entries[0][0] < cutoff:
                entries.popleft()
            if not entries:
                self._arp_targets.pop(sender_key, None)
        for sender_key, timestamp in list(self._last_arp_alert.items()):
            if timestamp < cutoff:
                self._last_arp_alert.pop(sender_key, None)


def _arp_who_has_request(packet: Any) -> Optional[tuple[str, str, str, float]]:
    """Extract ARP who-has requests and ignore replies, gratuitous ARP, and other non-request traffic."""
    from scapy.layers.l2 import ARP, Ether

    try:
        arp = packet.getlayer(ARP)
    except Exception:
        return None
    if arp is None or int(getattr(arp, "op", 0)) != 1:
        return None
    sender_ip = str(getattr(arp, "psrc", "0.0.0.0") or "0.0.0.0")
    target_ip = str(getattr(arp, "pdst", "0.0.0.0") or "0.0.0.0")
    ether = packet.getlayer(Ether)
    sender_mac = str(getattr(ether, "src", "00:00:00:00:00:00") or "00:00:00:00:00:00")
    if sender_ip in {"0.0.0.0", "255.255.255.255"} or target_ip in {"0.0.0.0", "255.255.255.255"}:
        return None
    if sender_ip == target_ip:
        return None
    return sender_ip, sender_mac, target_ip, float(getattr(packet, "time", time.time()))


class LivePacketCapture:
    """Background Scapy capture with explicit permission/error reporting."""

    def __init__(
        self,
        interface: Optional[str] = None,
        flow_timeout: float = 60.0,
        bpf_filter: str = "",
        address_filter: Optional[Callable[[str, str], bool]] = None,
        source_ip_windows: bool = False,
        source_window_packets: int = 10,
        source_window_seconds: float = 2.0,
        scan_distinct_hosts: int = 5,
        scan_distinct_ports: int = 10,
        scan_window_seconds: float = 2.0,
    ):
        self.interface = interface or detect_interface()
        self.assembler = (
            SourceIPWindowAssembler(source_window_packets, source_window_seconds)
            if source_ip_windows else FlowAssembler(flow_timeout)
        )
        self.bpf_filter = bpf_filter.strip()
        self.address_filter = address_filter
        self.scan_heuristic = ScanHeuristic(
            distinct_hosts=scan_distinct_hosts,
            distinct_ports=scan_distinct_ports,
            window_seconds=scan_window_seconds,
        )
        self.completed: list[Flow] = []
        self.rule_alerts: list[dict] = []
        self.metrics: dict[str, int] = {
            "packets_captured": 0,
            "packets_dropped_multicast": 0,
            "packets_dropped_link_local": 0,
            "packets_dropped_public": 0,
            "packets_dropped_demo_hosts": 0,
            "packets_dropped_bpf": 0,
            "arp_packets_seen": 0,
            "ip_flows_built": 0,
            "flows_withheld": 0,
            "rule_alerts_raised": 0,
        }
        self.arp_allowlist = ()
        self.arp_denylist = ()
        self.arp_broadcast_networks = ()
        self.arp_drop_public = False
        self.arp_demo_only = False
        self.arp_demo_hosts = ()
        self.error: Optional[str] = None
        self.running = False
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self.running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.running = False

    def poll_completed(self) -> list[Flow]:
        with self._lock:
            flows = self.completed
            self.completed = []
        return flows

    def poll_rule_alerts(self) -> list[dict]:
        with self._lock:
            alerts = self.rule_alerts
            self.rule_alerts = []
        return alerts

    def _capture_loop(self) -> None:
        try:
            from scapy.sendrecv import sniff
            while not self._stop.is_set():
                sniff_kwargs = {
                    "iface": self.interface,
                    "prn": self._on_packet,
                    "store": False,
                    "timeout": 1,
                }
                if self.bpf_filter:
                    sniff_kwargs["filter"] = self.bpf_filter
                sniff(**sniff_kwargs)
                self._queue(self.assembler.expire())
        except (PermissionError, OSError) as exc:
            self.error = (
                f"Live capture permission denied on {self.interface!r}. "
                "Run the dashboard with sudo or grant CAP_NET_RAW/CAP_NET_ADMIN "
                f"to the Python interpreter. Details: {exc}"
            )
        except Exception as exc:
            self.error = f"Live capture failed on {self.interface!r}: {exc}"
        finally:
            self.running = False

    def _on_packet(self, packet: Any) -> None:
        arp_info = _arp_who_has_request(packet)
        if arp_info is not None:
            sender_ip, sender_mac, target_ip, timestamp = arp_info
            with self._lock:
                self.metrics["arp_packets_seen"] += 1
            if self.arp_allowlist or self.arp_denylist or self.arp_broadcast_networks or self.arp_drop_public or self.arp_demo_only:
                try:
                    from dashboard.traffic_safety import flow_is_allowed

                    allowed = flow_is_allowed(
                        sender_ip,
                        target_ip,
                        allowlist=self.arp_allowlist,
                        denylist=self.arp_denylist,
                        broadcast_networks=self.arp_broadcast_networks,
                        drop_public=self.arp_drop_public,
                        demo_only=False,
                        demo_hosts=(),
                    )
                except Exception:
                    allowed = False
                if not allowed:
                    return
            rule_alert = self.scan_heuristic.process_arp_request(sender_ip, sender_mac, target_ip, timestamp)
            if rule_alert is not None:
                with self._lock:
                    self.rule_alerts.append(rule_alert)
                    self.metrics["rule_alerts_raised"] += 1
            return

        record = packet_to_record(packet)
        if record is None:
            return
        with self._lock:
            self.metrics["packets_captured"] += 1
        try:
            from dashboard.traffic_safety import flow_is_allowed
            source = record.src
            dest = record.dst
            if source.startswith("224.") or source.startswith("239.") or source.startswith("ff"):
                with self._lock:
                    self.metrics["packets_dropped_multicast"] += 1
                    return
            if any(ipaddress.ip_address(part).is_multicast for part in (source, dest)):
                with self._lock:
                    self.metrics["packets_dropped_multicast"] += 1
                    return
            if any(ipaddress.ip_address(part).is_link_local for part in (source, dest)):
                with self._lock:
                    self.metrics["packets_dropped_link_local"] += 1
                    return
            if self.address_filter is not None and not self.address_filter(source, dest):
                for part in (source, dest):
                    try:
                        addr = ipaddress.ip_address(part)
                    except ValueError:
                        continue
                    if addr.is_global and self.arp_drop_public:
                        with self._lock:
                            self.metrics["packets_dropped_public"] += 1
                        return
                    if self.arp_demo_only:
                        with self._lock:
                            self.metrics["packets_dropped_demo_hosts"] += 1
                        return
                return
        except Exception:
            pass
        rule_alert = self.scan_heuristic.process(record)
        if rule_alert is not None:
            with self._lock:
                self.rule_alerts.append(rule_alert)
                self.metrics["rule_alerts_raised"] += 1
        queued = self.assembler.add_packet(record)
        self._queue(queued)
        if queued:
            with self._lock:
                self.metrics["ip_flows_built"] += len(queued)

    def _queue(self, flows: list[Flow]) -> None:
        if flows:
            with self._lock:
                self.completed.extend(flows)


def detect_interface() -> str:
    """Return Scapy's active route interface, or its configured default."""
    from scapy.config import conf

    try:
        if conf.iface is not None:
            return str(conf.iface)
    except Exception:
        pass
    try:
        route = subprocess.run(
            ["ip", "route", "get", "8.8.8.8"],
            capture_output=True, text=True, check=True,
        ).stdout.split()
        if "dev" in route:
            return route[route.index("dev") + 1]
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    for _, interface in socket.if_nameindex():
        if interface != "lo":
            return interface
    raise RuntimeError("No non-loopback network interface was detected")
