"""Address filtering and out-of-distribution checks for live flows."""

from __future__ import annotations

import ipaddress
from typing import Iterable

from config import LABEL_MAP
from data.ood import FeatureOODGuard, load_ood_guard

IOT_SERVICE_PORTS = {
    23, 2323, 7547, 5555, 48101, 1883, 8883, 5683, 5684,
    502, 4840, 47808,
}


def parse_networks(values: str | Iterable[str] | None) -> tuple:
    """Parse comma-separated IPs/CIDRs, ignoring blank entries."""
    if values is None:
        return ()
    if isinstance(values, str):
        values = values.split(",")
    networks = []
    for value in values:
        value = str(value).strip()
        if value:
            networks.append(ipaddress.ip_network(value, strict=False))
    return tuple(networks)


def parse_demo_hosts(values: str | Iterable[str] | None) -> tuple:
    """Parse demo hosts as individual IP addresses, rejecting CIDR notation."""
    if values is None:
        return ()
    if isinstance(values, str):
        values = values.split(",")
    hosts = []
    for value in values:
        value = str(value).strip()
        if value:
            address = ipaddress.ip_address(value)
            hosts.append(
                ipaddress.ip_network(f"{address}/{address.max_prefixlen}")
            )
    return tuple(hosts)


def parse_iot_device_ips(values: str | Iterable[str] | None) -> tuple:
    """Parse protected device addresses as exact individual IPs."""
    return parse_demo_hosts(values)


def combine_host_networks(*host_lists: tuple) -> tuple:
    """Combine host network tuples without duplicate addresses."""
    combined = []
    seen = set()
    for hosts in host_lists:
        for host in hosts:
            key = (host.version, int(host.network_address), host.prefixlen)
            if key not in seen:
                seen.add(key)
                combined.append(host)
    return tuple(combined)


def effective_capture_allowlist(
    configured: tuple,
    interface_network: object | None,
    *,
    demo_hosts_only: bool,
    demo_hosts: tuple = (),
) -> tuple:
    """Resolve the packet allowlist without excluding selected demo hosts."""
    if demo_hosts_only:
        networks = list(configured)
        for host in demo_hosts:
            if host not in networks:
                networks.append(host)
        return tuple(networks)
    if configured:
        return configured
    return (interface_network,) if interface_network is not None else ()


def _matches_any(address, networks: tuple) -> bool:
    for network in networks:
        if address.version == network.version and address in network:
            return True
    return False


def flow_is_allowed(
    source_ip: str,
    dest_ip: str,
    *,
    allowlist: tuple = (),
    denylist: tuple = (),
    broadcast_networks: tuple = (),
    drop_public: bool = False,
    demo_only: bool = False,
    demo_hosts: tuple = (),
) -> bool:
    """Apply endpoint, special-address, public-address, and demo-host policy."""
    return flow_filter_reason(
        source_ip,
        dest_ip,
        allowlist=allowlist,
        denylist=denylist,
        broadcast_networks=broadcast_networks,
        drop_public=drop_public,
        demo_only=demo_only,
        demo_hosts=demo_hosts,
    ) is None


def flow_filter_reason(
    source_ip: str,
    dest_ip: str,
    *,
    allowlist: tuple = (),
    denylist: tuple = (),
    broadcast_networks: tuple = (),
    drop_public: bool = False,
    demo_only: bool = False,
    demo_hosts: tuple = (),
) -> str | None:
    """Return the first address-policy reason that rejects a flow."""
    try:
        source = ipaddress.ip_address(source_ip)
        destination = ipaddress.ip_address(dest_ip)
    except ValueError:
        return "invalid_address"

    endpoints = (source, destination)
    if any(address.is_multicast for address in endpoints):
        return "multicast"
    if any(address.is_link_local for address in endpoints):
        return "link_local"
    if any(
        address == ipaddress.ip_address("255.255.255.255")
        or _matches_any(address, broadcast_networks)
        for address in endpoints
    ):
        return "broadcast"
    if any(_matches_any(address, denylist) for address in endpoints):
        return "denylist"

    if drop_public and any(address.is_global for address in endpoints):
        return "public"
    if allowlist and not any(_matches_any(address, allowlist) for address in endpoints):
        return "allowlist_miss"
    if demo_only and (
        not demo_hosts
        or not any(_matches_any(address, demo_hosts) for address in endpoints)
    ):
        return "demo_hosts_only"
    return None


def is_impossible_network_label(
    label: int,
    *,
    is_ip_flow: bool,
    protocol: int | None = None,
    src_port: int | None = None,
    dst_port: int | None = None,
    packet_rate: float | None = None,
) -> bool:
    """Return True when a prediction violates the semantics of the live capture path."""
    label_name = LABEL_MAP.get(int(label))
    if label_name is None:
        return False

    if label_name == "MITM-ArpSpoofing":
        return is_ip_flow

    web_attack_names = {
        "SqlInjection",
        "XSS",
        "Uploading_Attack",
        "DictionaryBruteForce",
    }
    if is_ip_flow and label_name in web_attack_names:
        ports = {dst_port, src_port}
        if protocol != 6 or not ports.intersection({80, 443, 22, 2222, 8080, 8443}):
            return True

    ddos_like = {
        "DDoS-ACK_Fragmentation",
        "DDoS-HTTP_Flood",
        "DDoS-ICMP_Flood",
        "DDoS-ICMP_Fragmentation",
        "DDoS-PSHACK_Flood",
        "DDoS-RSTFIN_Flood",
        "DDoS-SlowLoris",
        "DDoS-SYN_Flood",
        "DDoS-SynonymousIP_Flood",
        "DDoS-TCP_Flood",
        "DDoS-UDP_Flood",
        "DDoS-UDP_Fragmentation",
        "DoS-HTTP_Flood",
        "DoS-SYN_Flood",
        "DoS-TCP_Flood",
        "DoS-UDP_Flood",
    }
    if (
        is_ip_flow
        and label_name in ddos_like
        and (packet_rate is None or packet_rate < 10.0)
    ):
        return True

    if label_name.startswith("Mirai-") and is_ip_flow and (
        protocol not in {6, 17}
        or not {src_port, dst_port}.intersection(IOT_SERVICE_PORTS)
    ):
        return True

    return False