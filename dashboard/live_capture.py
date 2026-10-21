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
import os
import socket
import subprocess
import threading
import time
import fcntl
import tempfile
import uuid
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

import numpy as np

from data.schema import FEATURE_NAMES
from dashboard.rule_alerts import (
    add_evidence_fields,
    correlate_rule_alert,
    rule_severity,
)

logger = logging.getLogger(__name__)
MAX_PACKETS_PER_FLOW = 10_000
MAX_ACTIVE_FLOWS = 4_096
MAX_CAPTURE_QUEUE = 2_048
MAX_RULE_ALERT_QUEUE = 1_024
MAX_TRACKED_SCAN_SOURCES = 4_096
MAX_PACKETS_PER_SOURCE_WINDOW = 4_096
DEFAULT_OUTBOUND_FLOW_TTL_SECONDS = 60.0
DEFAULT_MAX_OUTBOUND_FLOWS = 4_096


class InterfaceCaptureLock:
    """Process-level exclusive lock for one packet-capture interface."""

    def __init__(self, interface: str, lock_directory: Optional[str] = None):
        safe_interface = "".join(
            character if character.isalnum() or character in "-_." else "_"
            for character in interface
        )
        directory = lock_directory or tempfile.gettempdir()
        self.path = os.path.join(
            directory,
            f"xai-ids-capture-{os.getuid()}-{safe_interface}.lock",
        )
        self._handle = None

    def acquire(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        handle = open(self.path, "a", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise
        self._handle = handle

    def release(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()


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
    packets: deque[PacketRecord] = field(
        default_factory=lambda: deque(maxlen=MAX_PACKETS_PER_FLOW)
    )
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


class OutboundFlowTracker:
    """Bounded recent-flow table used to distinguish replies from probes."""

    def __init__(
        self,
        ttl_seconds: float = DEFAULT_OUTBOUND_FLOW_TTL_SECONDS,
        max_entries: int = DEFAULT_MAX_OUTBOUND_FLOWS,
    ):
        if ttl_seconds <= 0 or max_entries < 1:
            raise ValueError("outbound-flow TTL and capacity must be positive")
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._flows: OrderedDict[tuple[int, int, str, int], float] = OrderedDict()
        self._lock = threading.Lock()

    def record_outbound(
        self,
        packet: PacketRecord,
        local_addresses: frozenset[str],
    ) -> None:
        if (
            packet.protocol not in (6, 17)
            or packet.src not in local_addresses
            or packet.src_port <= 0
            or packet.dst_port <= 0
        ):
            return
        key = (packet.protocol, packet.src_port, packet.dst, packet.dst_port)
        with self._lock:
            self._prune_locked(packet.timestamp)
            self._flows[key] = packet.timestamp
            self._flows.move_to_end(key)
            while len(self._flows) > self.max_entries:
                self._flows.popitem(last=False)

    def matches_reply(
        self,
        packet: PacketRecord,
        local_addresses: frozenset[str],
    ) -> bool:
        if (
            packet.protocol not in (6, 17)
            or packet.dst not in local_addresses
            or packet.src_port <= 0
            or packet.dst_port <= 0
        ):
            return False
        if packet.protocol == 6 and not (
            "ack" in packet.flags or "rst" in packet.flags
        ):
            return False
        reverse_key = (
            packet.protocol,
            packet.dst_port,
            packet.src,
            packet.src_port,
        )
        with self._lock:
            self._prune_locked(packet.timestamp)
            return reverse_key in self._flows

    def matches_outbound_record(self, packet: PacketRecord) -> bool:
        """Check a reconstructed ICMP error against its embedded outbound flow."""
        if packet.protocol not in (6, 17) or packet.src_port <= 0 or packet.dst_port <= 0:
            return False
        key = (packet.protocol, packet.src_port, packet.dst, packet.dst_port)
        with self._lock:
            self._prune_locked(packet.timestamp)
            return key in self._flows

    def _prune_locked(self, now: float) -> None:
        expired = [
            key for key, timestamp in self._flows.items()
            if now - timestamp > self.ttl_seconds
        ]
        for key in expired:
            self._flows.pop(key, None)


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
    protocol = int(ip.nh if isinstance(ip, IPv6) else ip.proto)
    src_port = int(getattr(transport, "sport", 0))
    dst_port = int(getattr(transport, "dport", 0))
    header_length = (
        40 if isinstance(ip, IPv6)
        else int(getattr(ip, "ihl", 5) or 5) * 4
    )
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


def _icmp_unreachable_scan_record(
    packet: Any,
    protected_targets: tuple[str, ...],
) -> Optional[PacketRecord]:
    """Recover the original probed target and port from an ICMP unreachable."""
    if not protected_targets:
        return None
    from scapy.layers.inet import ICMP, IP, IPerror, TCPerror, UDPerror

    try:
        icmp = packet.getlayer(ICMP)
        embedded_ip = packet.getlayer(IPerror)
        outer_ip = packet.getlayer(IP)
    except AttributeError:
        return None
    if (
        icmp is None
        or int(getattr(icmp, "type", -1)) != 3
        or embedded_ip is None
        or outer_ip is None
        or str(embedded_ip.dst) not in protected_targets
    ):
        return None
    embedded_transport = (
        packet.getlayer(TCPerror) or packet.getlayer(UDPerror)
    )
    if embedded_transport is None:
        return None
    protocol = int(getattr(embedded_ip, "proto", 0) or 0)
    if protocol not in (6, 17):
        return None
    flags: set[str] = {"icmp_unreachable"}
    if protocol == 6:
        flag_names = {
            "F": "fin", "S": "syn", "R": "rst", "P": "psh",
            "A": "ack", "U": "urg", "E": "ece", "C": "cwe",
        }
        flags.update(
            name
            for token, name in flag_names.items()
            if token in str(getattr(embedded_transport, "flags", ""))
        )
    return PacketRecord(
        timestamp=float(getattr(packet, "time", time.time())),
        length=len(packet),
        payload_length=0,
        src=str(outer_ip.dst),
        dst=str(embedded_ip.dst),
        src_port=int(getattr(embedded_transport, "sport", 0) or 0),
        dst_port=int(getattr(embedded_transport, "dport", 0) or 0),
        protocol=protocol,
        header_length=20,
        flags=flags,
    )


class FlowAssembler:
    """Group packets into bidirectional five-tuple flows and expire idle flows."""

    def __init__(self, flow_timeout: float = 60.0, max_active_flows: int = MAX_ACTIVE_FLOWS):
        if flow_timeout <= 0 or max_active_flows < 1:
            raise ValueError("flow timeout and active-flow limit must be positive")
        self.flow_timeout = flow_timeout
        self.max_active_flows = max_active_flows
        self.flows: OrderedDict[tuple, Flow] = OrderedDict()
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
                if len(self.flows) >= self.max_active_flows:
                    _, oldest = self.flows.popitem(last=False)
                    completed.append(oldest)
                flow = Flow(key, packet.timestamp, packet.timestamp, (packet.src, packet.src_port))
                self.flows[key] = flow
            else:
                self.flows.move_to_end(key)
            flow.add(packet)
        return completed

    def expire(self, now: Optional[float] = None) -> list[Flow]:
        with self._lock:
            return self._expire_locked(now if now is not None else time.time())

    def flush(self) -> list[Flow]:
        with self._lock:
            flows = list(self.flows.values())
            self.flows.clear()
            return flows

    def _expire_locked(self, now: float) -> list[Flow]:
        expired = [flow for flow in self.flows.values() if now - flow.last_seen >= self.flow_timeout]
        for flow in expired:
            self.flows.pop(flow.key, None)
        return expired


class SourceIPWindowAssembler:
    """Group packets by source IP until a packet-count or time limit is reached."""

    def __init__(
        self,
        max_packets: int = 10,
        window_seconds: float = 2.0,
        max_sources: int = MAX_TRACKED_SCAN_SOURCES,
    ):
        if max_packets < 1 or window_seconds <= 0 or max_sources < 1:
            raise ValueError("window and packet/source limits must be positive")
        self.max_packets = max_packets
        self.window_seconds = window_seconds
        self.max_sources = max_sources
        self.windows: OrderedDict[str, Flow] = OrderedDict()
        self._lock = threading.Lock()

    def add_packet(self, packet: PacketRecord) -> list[Flow]:
        completed = []
        with self._lock:
            completed.extend(self._expire_locked(packet.timestamp))
            flow = self.windows.get(packet.src)
            if flow is None:
                if len(self.windows) >= self.max_sources:
                    _, oldest = self.windows.popitem(last=False)
                    completed.append(oldest)
                peer = (packet.dst, packet.dst_port)
                flow = Flow(
                    key=((packet.src, 0), peer, packet.protocol),
                    first_seen=packet.timestamp,
                    last_seen=packet.timestamp,
                    forward_endpoint=(packet.src, 0),
                    direction_source_ip=packet.src,
                )
                self.windows[packet.src] = flow
            else:
                self.windows.move_to_end(packet.src)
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

    def flush(self) -> list[Flow]:
        with self._lock:
            flows = list(self.windows.values())
            self.windows.clear()
            return flows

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
        max_sources: int = MAX_TRACKED_SCAN_SOURCES,
        allowed_networks: tuple = (),
        protected_hosts: Optional[tuple] = None,
    ):
        if distinct_hosts < 1 or distinct_ports < 1 or max_sources < 1:
            raise ValueError("scan thresholds must be at least 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be greater than 0")
        self.distinct_hosts = distinct_hosts
        self.distinct_ports = distinct_ports
        self.window_seconds = window_seconds
        self.max_sources = max_sources
        self.allowed_networks = allowed_networks
        self.protected_hosts = protected_hosts
        self._packets: OrderedDict[str, deque[PacketRecord]] = OrderedDict()
        self._last_alert: OrderedDict[str, float] = OrderedDict()
        self._arp_targets: OrderedDict[
            tuple[str, str], deque[tuple[float, str]]
        ] = OrderedDict()
        self._last_arp_alert: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._lock = threading.Lock()

    def process(self, packet: PacketRecord) -> Optional[dict]:
        """Observe one already-filtered packet and return a rule alert if due."""
        with self._lock:
            cutoff = packet.timestamp - self.window_seconds
            self._prune_locked(cutoff)
            packets = self._packets.get(packet.src)
            if packets is None:
                self._ensure_capacity_locked(self._packets, self._last_alert)
                packets = deque(maxlen=MAX_PACKETS_PER_SOURCE_WINDOW)
                self._packets[packet.src] = packets
            else:
                self._packets.move_to_end(packet.src)
            packets.append(packet)

            hosts = {
                item.dst for item in packets
                if self._is_local_destination(item.dst)
            }
            ports_by_host: dict[str, set[int]] = defaultdict(set)
            for item in packets:
                if (
                    item.protocol in (6, 17)
                    and item.dst_port > 0
                    and self._is_scan_probe(item)
                    and self._is_local_destination(item.dst)
                    and self._is_protected_destination(item.dst)
                ):
                    ports_by_host[item.dst].add(item.dst_port)

            alert_type = None
            destination = "multiple hosts"
            count = len(hosts)
            threshold = self.distinct_hosts
            ports_sample: list[int] = []
            if count >= self.distinct_hosts:
                relevant_packets = [
                    item for item in packets
                    if item.dst in hosts and self._is_local_destination(item.dst)
                ]
            else:
                relevant_packets = []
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
                    threshold = self.distinct_ports
                    relevant_packets = [
                        item for item in packets
                        if item.dst == destination
                        and item.dst_port in host_ports
                        and item.protocol in (6, 17)
                    ]
                    ports_sample = list(dict.fromkeys(
                        item.dst_port for item in relevant_packets
                    ))[:10]

            last_alert = self._last_alert.get(packet.src)
            if alert_type is None or (
                last_alert is not None
                and packet.timestamp - last_alert < self.window_seconds
            ):
                return None

            self._last_alert[packet.src] = packet.timestamp
            self._last_alert.move_to_end(packet.src)
            protocols = sorted({
                self.PROTOCOL_NAMES.get(item.protocol, f"IP protocol {item.protocol}")
                for item in relevant_packets
            })
            protocol_mix = ", ".join(protocols)
            target_ips = (
                sorted(hosts)[:20]
                if alert_type.startswith("Possible host discovery")
                else [destination]
            )
            targets_truncated = (
                alert_type.startswith("Possible host discovery")
                and len(hosts) > len(target_ips)
            )
            if alert_type.startswith("Possible host discovery"):
                explanation = (
                    f"Source {packet.src} contacted {count} distinct destination IPs "
                    f"within {self.window_seconds:g} s. Protocol mix: {protocol_mix}. "
                    f"Counted targets: {', '.join(target_ips)}"
                    f"{' (list capped at 20)' if targets_truncated else ''}. "
                    "No block recommendation."
                )
            else:
                explanation = (
                    f"Source {packet.src} contacted {count} distinct destination ports "
                    f"on {destination} within {self.window_seconds:g} s. "
                    f"Protocol mix: {protocol_mix}. Counted target: {destination}. "
                    "No block recommendation."
                )
            protected_target = next(
                (
                    target for target in hosts
                    if self._is_protected_destination(target)
                ),
                None,
            )
            if protected_target is not None:
                explanation += f" target: {protected_target}."
            first_seen = min(item.timestamp for item in relevant_packets)
            last_seen = max(item.timestamp for item in relevant_packets)
            return {
                "timestamp": packet.timestamp,
                "first_seen": first_seen,
                "last_seen": last_seen,
                "source_ip": packet.src,
                "dest_ip": destination,
                "alert_type": alert_type,
                "distinct_count": count,
                "observed_count": count,
                "threshold": threshold,
                "target_ips": target_ips,
                "targets_truncated": targets_truncated,
                "protected_target_ip": protected_target,
                "window_seconds": self.window_seconds,
                "rate_per_second": count / self.window_seconds,
                "protocol_mix": protocol_mix,
                "port_sample": ports_sample,
                "scanned_range": next(
                    (
                        str(network)
                        for network in self.allowed_networks
                        if any(
                            ipaddress.ip_address(target) in network
                            for target in hosts
                        )
                    ),
                    str(self.allowed_networks[0]) if self.allowed_networks else None,
                ),
                "explanation": explanation,
            }

    def _is_local_destination(self, destination: str) -> bool:
        try:
            address = ipaddress.ip_address(destination)
        except ValueError:
            return False
        if (
            not address.is_private
            or address.is_multicast
            or address.is_link_local
            or address.is_loopback
            or address.is_unspecified
            or address == ipaddress.ip_address("255.255.255.255")
        ):
            return False
        return any(
            address.version == network.version and address in network
            for network in self.allowed_networks
        )

    def _is_protected_destination(self, destination: str) -> bool:
        if self.protected_hosts is None:
            return True
        try:
            address = ipaddress.ip_address(destination)
        except ValueError:
            return False
        return any(
            address.version == network.version and address in network
            for network in self.protected_hosts
        )

    @staticmethod
    def _is_scan_probe(packet: PacketRecord) -> bool:
        if packet.protocol == 17:
            return True
        if packet.protocol != 6:
            return False
        if "icmp_unreachable" in packet.flags:
            return "syn" in packet.flags and "ack" not in packet.flags
        return "syn" in packet.flags and "ack" not in packet.flags

    def process_arp_request(
        self,
        sender_ip: str,
        sender_mac: str,
        target_ip: str,
        timestamp: float,
        protected_target_ip: Optional[str] = None,
    ) -> Optional[dict]:
        """Detect an ARP who-has sweep from a sender over a sliding window."""
        with self._lock:
            cutoff = timestamp - self.window_seconds
            self._prune_locked(cutoff)
            key = (sender_ip, sender_mac)
            targets = self._arp_targets.get(key)
            if targets is None:
                self._ensure_capacity_locked(self._arp_targets, self._last_arp_alert)
                targets = deque(maxlen=MAX_PACKETS_PER_SOURCE_WINDOW)
                self._arp_targets[key] = targets
            else:
                self._arp_targets.move_to_end(key)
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
            self._last_arp_alert.move_to_end(key)
            explanation = (
                f"Sender {sender_ip} ({sender_mac}) queried {len(distinct_targets)} distinct target IPs "
                f"with ARP who-has requests within {self.window_seconds:g} s. "
                "No block recommendation."
            )
            target_ips = sorted(distinct_targets)[:20]
            protected_target = protected_target_ip or next(
                (
                    target for target in distinct_targets
                    if self._is_protected_destination(target)
                ),
                None,
            )
            scanned_range = next(
                (
                    str(network)
                    for network in self.allowed_networks
                    if any(
                        ipaddress.ip_address(target) in network
                        for target in distinct_targets
                    )
                ),
                str(self.allowed_networks[0]) if self.allowed_networks else None,
            )
            first_seen = min(event_time for event_time, _ in targets)
            last_seen = max(event_time for event_time, _ in targets)
            return {
                "timestamp": timestamp,
                "first_seen": first_seen,
                "last_seen": last_seen,
                "source_ip": sender_ip,
                "source_mac": sender_mac,
                "dest_ip": sender_mac,
                "alert_type": "Possible host discovery (rule-based, ARP sweep)",
                "distinct_count": len(distinct_targets),
                "observed_count": len(distinct_targets),
                "threshold": self.distinct_hosts,
                "target_ips": target_ips,
                "targets_truncated": len(distinct_targets) > len(target_ips),
                "protected_target_ip": protected_target,
                "window_seconds": self.window_seconds,
                "rate_per_second": len(distinct_targets) / self.window_seconds,
                "protocol_mix": "ARP",
                "port_sample": [],
                "scanned_range": scanned_range,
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

    def _ensure_capacity_locked(self, primary: OrderedDict, companion: OrderedDict) -> None:
        if len(primary) >= self.max_sources:
            oldest, _ = primary.popitem(last=False)
            companion.pop(oldest, None)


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
        address_filter_reason: Optional[Callable[[str, str], Optional[str]]] = None,
        source_ip_windows: bool = False,
        source_window_packets: int = 10,
        source_window_seconds: float = 2.0,
        scan_distinct_hosts: int = 5,
        scan_distinct_ports: int = 10,
        scan_window_seconds: float = 2.0,
        promiscuous: bool = False,
        scan_allowlist: tuple = (),
        protected_targets: Optional[tuple] = None,
        attacker_ips: tuple = (),
        local_addresses: tuple[str, ...] = (),
        outbound_flow_ttl_seconds: float = DEFAULT_OUTBOUND_FLOW_TTL_SECONDS,
        max_outbound_flows: int = DEFAULT_MAX_OUTBOUND_FLOWS,
        session_id: Optional[str] = None,
        lock_directory: Optional[str] = None,
        restart_backoff_seconds: float = 1.0,
        max_restart_backoff_seconds: float = 30.0,
    ):
        self.interface = detect_interface() if interface is None else interface
        if not self.interface.strip():
            raise ValueError("capture interface must not be empty")
        if restart_backoff_seconds <= 0 or max_restart_backoff_seconds < restart_backoff_seconds:
            raise ValueError("capture restart backoff limits are invalid")
        self.restart_backoff_seconds = restart_backoff_seconds
        self.max_restart_backoff_seconds = max_restart_backoff_seconds
        self.restart_count = 0
        self.started_at: Optional[float] = None
        self.first_packet_at: Optional[float] = None
        self.first_rule_threshold_at: Optional[float] = None
        self.last_rule_alert_queued_at: Optional[float] = None
        self.last_packet_time: Optional[float] = None
        self.assembler = (
            SourceIPWindowAssembler(source_window_packets, source_window_seconds)
            if source_ip_windows else FlowAssembler(flow_timeout)
        )
        self.bpf_filter = bpf_filter.strip()
        self.promiscuous = promiscuous
        self.address_filter = address_filter
        self.address_filter_reason = address_filter_reason
        protected_networks = tuple(
            value
            if isinstance(value, (ipaddress.IPv4Network, ipaddress.IPv6Network))
            else ipaddress.ip_network(
                f"{ipaddress.ip_address(str(value))}/"
                f"{ipaddress.ip_address(str(value)).max_prefixlen}"
            )
            for value in (protected_targets or ())
        )
        self.scan_heuristic = ScanHeuristic(
            distinct_hosts=scan_distinct_hosts,
            distinct_ports=scan_distinct_ports,
            window_seconds=scan_window_seconds,
            allowed_networks=scan_allowlist,
            protected_hosts=protected_networks if protected_targets is not None else None,
        )
        self.protected_target_ips = tuple(
            str(value.network_address)
            if isinstance(value, (ipaddress.IPv4Network, ipaddress.IPv6Network))
            else str(value)
            for value in protected_networks
        )
        self.attacker_ips = frozenset(
            str(ipaddress.ip_address(str(value))) for value in attacker_ips
        )
        self.session_id = session_id or uuid.uuid4().hex
        self.local_addresses = frozenset(
            str(ipaddress.ip_address(str(value))) for value in local_addresses
        )
        self.outbound_flows = OutboundFlowTracker(
            ttl_seconds=outbound_flow_ttl_seconds,
            max_entries=max_outbound_flows,
        )
        self.target_visibility_counts = {
            target: 0 for target in self.protected_target_ips
        }
        self.arp_requests_by_source: dict[str, int] = {}
        self.metrics: dict[str, int] = {
            "packets_captured": 0,
            "packets_accepted": 0,
            "ip_packets_passed_filters": 0,
            "packets_dropped_allowlist_miss": 0,
            "packets_dropped_denylist": 0,
            "packets_dropped_broadcast": 0,
            "packets_dropped_filter_other": 0,
            "packets_dropped_invalid_address": 0,
            "packets_dropped_processing_error": 0,
            "packets_dropped_non_ip": 0,
            "packets_dropped_multicast": 0,
            "packets_dropped_link_local": 0,
            "packets_dropped_public": 0,
            "packets_dropped_demo_hosts": 0,
            "packets_dropped_bpf": 0,
            "arp_packets_seen": 0,
            "ip_flows_built": 0,
            "flows_withheld": 0,
            "rule_alerts_raised": 0,
            "flows_dropped_queue": 0,
            "rule_alerts_dropped_queue": 0,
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
        self._interface_lock = InterfaceCaptureLock(
            self.interface, lock_directory=lock_directory
        )
        self._processing_error_logged = False
        self.completed: deque[Flow] = deque(maxlen=MAX_CAPTURE_QUEUE)
        self.rule_alerts: deque[dict] = deque(maxlen=MAX_RULE_ALERT_QUEUE)
        self.rule_alert_history: deque[dict] = deque(maxlen=MAX_RULE_ALERT_QUEUE)

    def start(self) -> None:
        if self.running:
            return
        try:
            self._interface_lock.acquire()
        except BlockingIOError:
            self.error = (
                f"Another XAI-IDS process already owns capture interface "
                f"{self.interface!r}."
            )
            logger.error(
                "capture_interface_already_owned",
                extra={"event": "capture_lock_refused", "interface": self.interface},
            )
            return
        self._stop.clear()
        self.running = True
        self.started_at = time.time()
        self.error = None
        logger.info(
            "capture started",
            extra={
                "event": "capture_started",
                "interface": self.interface,
                "capture_started_at": self._format_timestamp(self.started_at),
            },
        )
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        if thread is None or not thread.is_alive():
            self.running = False
            self._interface_lock.release()

    def seconds_since_last_packet(self, now: Optional[float] = None) -> Optional[float]:
        reference = self.last_packet_time or self.started_at
        if reference is None:
            return None
        return max((time.time() if now is None else now) - reference, 0.0)

    def poll_completed(self) -> list[Flow]:
        with self._lock:
            flows = list(self.completed)
            self.completed.clear()
        return flows

    def poll_rule_alerts(self) -> list[dict]:
        with self._lock:
            alerts = list(self.rule_alerts)
            self.rule_alerts.clear()
        return alerts

    def _capture_loop(self) -> None:
        backoff = self.restart_backoff_seconds
        try:
            from scapy.sendrecv import sniff
            while not self._stop.is_set():
                sniff_kwargs = {
                    "iface": self.interface,
                    "prn": self._safe_on_packet,
                    "store": False,
                    "timeout": 1,
                    "promisc": self.promiscuous,
                }
                if self.bpf_filter:
                    sniff_kwargs["filter"] = self.bpf_filter
                try:
                    sniff(**sniff_kwargs)
                    self.error = None
                    backoff = self.restart_backoff_seconds
                except Exception as exc:
                    self.error = f"Live capture failed on {self.interface!r}; retrying: {exc}"
                    self.restart_count += 1
                    logger.exception(
                        "capture_failed",
                        extra={"event": "capture_restart", "restart_count": self.restart_count},
                    )
                    if self._stop.wait(backoff):
                        break
                    backoff = min(backoff * 2, self.max_restart_backoff_seconds)
                    continue
                self._queue(self.assembler.expire())
        except Exception as exc:
            self.error = f"Live capture could not initialize on {self.interface!r}: {exc}"
            logger.exception("capture_initialization_failed", extra={"event": "capture_failed"})
        finally:
            self.running = False
            self._interface_lock.release()

    def _on_packet(self, packet: Any) -> None:
        packet_timestamp = float(getattr(packet, "time", time.time()))
        first_packet = False
        with self._lock:
            self.metrics["packets_captured"] += 1
            if self.first_packet_at is None:
                self.first_packet_at = packet_timestamp
                first_packet = True
        if first_packet:
            logger.info(
                "first packet captured",
                extra={
                    "event": "first_packet_captured",
                    "interface": self.interface,
                    "first_packet_captured_at": self._format_timestamp(
                        packet_timestamp
                    ),
                },
            )

        from scapy.layers.l2 import ARP

        try:
            arp_layer = packet.getlayer(ARP)
        except AttributeError:
            arp_layer = None
        if arp_layer is not None:
            sender_ip = str(getattr(arp_layer, "psrc", "0.0.0.0") or "0.0.0.0")
            target_ip = str(getattr(arp_layer, "pdst", "0.0.0.0") or "0.0.0.0")
            with self._lock:
                self.metrics["arp_packets_seen"] += 1
                self.last_packet_time = float(getattr(packet, "time", time.time()))
                if int(getattr(arp_layer, "op", 0) or 0) == 1:
                    if (
                        sender_ip not in self.arp_requests_by_source
                        and len(self.arp_requests_by_source) >= MAX_TRACKED_SCAN_SOURCES
                    ):
                        self.arp_requests_by_source.pop(
                            next(iter(self.arp_requests_by_source))
                        )
                    self.arp_requests_by_source[sender_ip] = (
                        self.arp_requests_by_source.get(sender_ip, 0) + 1
                    )
                self._count_target_visibility_locked(sender_ip, target_ip)
            if not self._address_pair_allowed(
                sender_ip,
                target_ip,
                demo_only=False,
                demo_hosts=(),
                arp=True,
            ):
                return
            arp_info = _arp_who_has_request(packet)
            if arp_info is not None:
                sender_ip, sender_mac, target_ip, timestamp = arp_info
                rule_alert = self.scan_heuristic.process_arp_request(
                    sender_ip,
                    sender_mac,
                    target_ip,
                    timestamp,
                    protected_target_ip=(
                        self.protected_target_ips[0]
                        if self.protected_target_ips
                        else None
                    ),
                )
                if rule_alert is not None:
                    self._queue_rule_alert(rule_alert)
            with self._lock:
                self.metrics["packets_accepted"] += 1
            return

        record = packet_to_record(packet)
        if record is None:
            with self._lock:
                self.metrics["packets_dropped_non_ip"] += 1
            return
        with self._lock:
            self.last_packet_time = record.timestamp
            self._count_target_visibility_locked(record.src, record.dst)
        self.outbound_flows.record_outbound(record, self.local_addresses)
        is_reply = self.outbound_flows.matches_reply(record, self.local_addresses)
        if not self._address_pair_allowed(
            record.src,
            record.dst,
            demo_only=self.arp_demo_only,
            demo_hosts=self.arp_demo_hosts,
        ):
            return
        icmp_scan_record = _icmp_unreachable_scan_record(
            packet, self.protected_target_ips
        )
        scan_record = icmp_scan_record or record
        is_reply = is_reply or (
            icmp_scan_record is not None
            and self.outbound_flows.matches_outbound_record(icmp_scan_record)
        )
        rule_alert = None if is_reply else self.scan_heuristic.process(scan_record)
        if rule_alert is not None:
            self._queue_rule_alert(rule_alert)
        queued = self.assembler.add_packet(record)
        self._queue(queued)
        with self._lock:
            self.metrics["packets_accepted"] += 1
            self.metrics["ip_packets_passed_filters"] += 1

    def _safe_on_packet(self, packet: Any) -> None:
        try:
            self._on_packet(packet)
        except Exception as exc:
            with self._lock:
                self.metrics["packets_dropped_processing_error"] += 1
                should_log = not self._processing_error_logged
                self._processing_error_logged = True
            if should_log:
                logger.error(
                    "capture_packet_processing_failed",
                    extra={
                        "event": "packet_processing_failed",
                        "exception_type": type(exc).__name__,
                        "exception_message": str(exc)[:200],
                        "packet_context": self._packet_context(packet),
                    },
                )

    @staticmethod
    def _packet_context(packet: Any) -> dict[str, Any]:
        context: dict[str, Any] = {"packet_type": type(packet).__name__}
        try:
            context["layers"] = [layer.__name__ for layer in packet.layers()]
        except Exception:
            context["layers"] = []
        for layer_name, fields in (
            ("IP", ("src", "dst", "proto")),
            ("IPv6", ("src", "dst", "nh")),
            ("ARP", ("op", "psrc", "pdst", "hwsrc", "hwdst")),
        ):
            try:
                from scapy.layers.inet import IP
                from scapy.layers.inet6 import IPv6
                from scapy.layers.l2 import ARP

                layer_type = {"IP": IP, "IPv6": IPv6, "ARP": ARP}[layer_name]
                layer = packet.getlayer(layer_type)
                if layer is not None:
                    context[layer_name] = {
                        field_name: str(getattr(layer, field_name, ""))
                        for field_name in fields
                    }
            except Exception:
                continue
        return context

    def _address_pair_allowed(
        self,
        source: str,
        destination: str,
        *,
        demo_only: bool,
        demo_hosts: tuple,
        arp: bool = False,
    ) -> bool:
        try:
            if arp:
                from dashboard.traffic_safety import flow_filter_reason

                reason = flow_filter_reason(
                    source,
                    destination,
                    allowlist=self.arp_allowlist,
                    denylist=self.arp_denylist,
                    broadcast_networks=self.arp_broadcast_networks,
                    drop_public=self.arp_drop_public,
                    demo_only=False,
                    demo_hosts=(),
                )
                allowed = reason is None
            else:
                reason = (
                    self.address_filter_reason(source, destination)
                    if self.address_filter_reason is not None else None
                )
                allowed = (
                    self.address_filter(source, destination)
                    if self.address_filter is not None else reason is None
                )
        except (ValueError, TypeError) as exc:
            self.error = f"Live packet address validation failed; packet withheld: {exc}"
            logger.warning("packet_validation_failed", extra={"event": "packet_withheld"})
            reason = "invalid_address"
            allowed = False
        except Exception as exc:
            self.error = f"Live packet filtering failed; packet withheld: {exc}"
            logger.exception("packet_filter_failed", extra={"event": "packet_withheld"})
            reason = "filter_other"
            allowed = False
        if allowed:
            return True
        if reason is None:
            reason = self._fallback_policy_reason(
                source, destination, demo_only=demo_only, demo_hosts=demo_hosts
            )
        self._count_packet_drop(reason)
        return False

    def _fallback_policy_reason(
        self,
        source: str,
        destination: str,
        *,
        demo_only: bool,
        demo_hosts: tuple,
    ) -> str:
        endpoints = (source, destination)
        try:
            addresses = tuple(ipaddress.ip_address(value) for value in endpoints)
        except ValueError:
            return "invalid_address"
        if any(address.is_multicast for address in addresses):
            return "multicast"
        if any(address.is_link_local for address in addresses):
            return "link_local"
        if any(address == ipaddress.ip_address("255.255.255.255") for address in addresses):
            return "broadcast"
        if self.arp_drop_public and any(address.is_global for address in addresses):
            return "public"
        if demo_only and not any(
            address.version == network.version and address in network
            for address in addresses for network in demo_hosts
        ):
            return "demo_hosts_only"
        return "filter_other"

    def _count_packet_drop(self, reason: str) -> None:
        metric = {
            "allowlist_miss": "packets_dropped_allowlist_miss",
            "denylist": "packets_dropped_denylist",
            "broadcast": "packets_dropped_broadcast",
            "demo_hosts_only": "packets_dropped_demo_hosts",
            "public": "packets_dropped_public",
            "multicast": "packets_dropped_multicast",
            "link_local": "packets_dropped_link_local",
            "invalid_address": "packets_dropped_invalid_address",
            "filter_other": "packets_dropped_filter_other",
            "processing_error": "packets_dropped_processing_error",
            "non_ip": "packets_dropped_non_ip",
        }.get(reason, "packets_dropped_filter_other")
        with self._lock:
            self.metrics[metric] += 1

    def _queue(self, flows: list[Flow]) -> None:
        if flows:
            with self._lock:
                self.metrics["ip_flows_built"] += len(flows)
                overflow = max(0, len(self.completed) + len(flows) - self.completed.maxlen)
                self.metrics["flows_dropped_queue"] += overflow
                self.completed.extend(flows)

    def flush_flows(self) -> None:
        self._queue(self.assembler.flush())

    def _count_target_visibility_locked(self, source: str, destination: str) -> None:
        for target in self.target_visibility_counts:
            if source == target or destination == target:
                self.target_visibility_counts[target] += 1

    def target_visibility(self, now: Optional[float] = None) -> dict[str, dict[str, Any]]:
        """Return per-target packet visibility after the initial ten-second window."""
        elapsed = max(
            (time.time() if now is None else now) - self.started_at,
            0.0,
        ) if self.started_at is not None else 0.0
        with self._lock:
            counts = dict(self.target_visibility_counts)
        return {
            target: {
                "status": (
                    "visible" if count
                    else (
                        f"NOT VISIBLE: no packets to/from {target} seen in "
                        f"{min(int(elapsed), 10)} seconds"
                        if elapsed >= 10 else f"waiting for 10-second check ({int(elapsed)}s)"
                    )
                ),
                "packets_to_or_from_target": count,
                "seconds_observed": min(int(elapsed), 10),
                "likely_causes_if_not_visible": (
                    "Wi-Fi client isolation, unicast traffic between other clients, "
                    "or capture not running in the traffic path."
                ),
            }
            for target, count in counts.items()
        }

    def _queue_rule_alert(self, alert: dict) -> None:
        alert.setdefault("alert_id", uuid.uuid4().hex)
        alert["rule_alert"] = True
        alert["session_id"] = self.session_id
        alert["class_name"] = alert.get("alert_type", "Rule alert")
        alert["timestamp_epoch"] = alert.get("timestamp")
        add_evidence_fields(alert)
        alert["severity"] = rule_severity(alert["evidence_band"])
        threshold_timestamp = float(alert.get("timestamp") or time.time())
        if self.first_rule_threshold_at is None:
            self.first_rule_threshold_at = threshold_timestamp
        queued_at = time.time()
        alert.update(
            {
                "capture_started_at": self._format_timestamp(self.started_at),
                "first_packet_captured_at": self._format_timestamp(
                    self.first_packet_at
                ),
                "first_rule_threshold_at": self._format_timestamp(
                    self.first_rule_threshold_at
                ),
                "rule_threshold_crossed_at": self._format_timestamp(
                    threshold_timestamp
                ),
                "rule_alert_queued_at": self._format_timestamp(queued_at),
            }
        )
        with self._lock:
            timestamp = float(alert.get("timestamp") or time.time())
            cutoff = timestamp - 5 * 60
            while (
                self.rule_alert_history
                and float(self.rule_alert_history[0].get("timestamp") or 0) < cutoff
            ):
                self.rule_alert_history.popleft()
            related = correlate_rule_alert(
                alert,
                list(self.rule_alert_history),
            )
            alert["correlated_alert_ids"] = [
                item["alert_id"]
                for item in related
                if item.get("alert_id")
            ]
            self.rule_alert_history.append(alert)
            if len(self.rule_alerts) == self.rule_alerts.maxlen:
                self.metrics["rule_alerts_dropped_queue"] += 1
            self.rule_alerts.append(alert)
            self.metrics["rule_alerts_raised"] += 1
            self.last_rule_alert_queued_at = queued_at
        logger.info(
            "rule alert queued",
            extra={
                "event": "rule_alert_queued",
                "alert_id": alert["alert_id"],
                "interface": self.interface,
                "source_ip": alert.get("source_ip"),
                "alert_type": alert.get("alert_type"),
                "rule_threshold_crossed_at": alert["rule_threshold_crossed_at"],
                "rule_alert_queued_at": alert["rule_alert_queued_at"],
            },
        )

    @staticmethod
    def _format_timestamp(timestamp: Optional[float]) -> Optional[str]:
        if timestamp is None:
            return None
        return datetime.fromtimestamp(timestamp).astimezone().isoformat(
            timespec="milliseconds"
        )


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
