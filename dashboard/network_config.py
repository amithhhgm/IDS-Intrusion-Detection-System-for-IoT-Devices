"""Runtime network discovery and safe live-capture configuration resolution."""

from __future__ import annotations

import ipaddress
import re
import subprocess
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class NetworkResolution:
    interface_ip: str | None
    interface_network: ipaddress.IPv4Network | None
    monitor_ip: str | None
    allowlist: tuple[ipaddress._BaseNetwork, ...]
    demo_hosts: tuple[ipaddress._BaseNetwork, ...]
    attacker_ips: tuple[str, ...]
    gateway_ip: str | None
    neighbors: tuple[str, ...]
    sources: dict[str, str]
    warnings: tuple[str, ...]


def interface_ipv4(interface: str, runner=subprocess.run) -> tuple[str | None, ipaddress.IPv4Network | None]:
    result = runner(
        ["ip", "-4", "-o", "addr", "show", "dev", interface],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 4:
            address = ipaddress.ip_interface(fields[3])
            if isinstance(address, ipaddress.IPv4Interface):
                return str(address.ip), address.network
    return None, None


def default_gateway(interface: str, runner=subprocess.run) -> str | None:
    result = runner(
        ["ip", "route", "show", "default", "dev", interface],
        capture_output=True,
        text=True,
        check=False,
    )
    match = re.search(r"\bvia\s+(\S+)", result.stdout)
    return match.group(1) if match else None


def interface_neighbors(interface: str, runner=subprocess.run) -> tuple[str, ...]:
    result = runner(
        ["ip", "neigh", "show", "dev", interface],
        capture_output=True,
        text=True,
        check=False,
    )
    addresses = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if fields:
            try:
                address = ipaddress.ip_address(fields[0])
            except ValueError:
                continue
            if address.version == 4:
                addresses.append(str(address))
    return tuple(dict.fromkeys(addresses))


def _parse_networks(values: str | Iterable[str] | None) -> tuple:
    if not values:
        return ()
    if isinstance(values, str):
        values = values.split(",")
    result = []
    for value in values:
        value = str(value).strip()
        if value:
            result.append(ipaddress.ip_network(value, strict=False))
    return tuple(result)


def _parse_hosts(values: str | Iterable[str] | None) -> tuple:
    if not values:
        return ()
    if isinstance(values, str):
        values = values.split(",")
    return tuple(
        ipaddress.ip_network(f"{value.strip()}/32")
        for value in values
        if str(value).strip()
    )


def resolve_network(
    interface: str,
    configured_monitor_ip: str | None = None,
    configured_allowlist: str | Iterable[str] | None = None,
    demo_hosts: str | Iterable[str] | None = None,
    attacker_ips: str | Iterable[str] | None = None,
    *,
    runner=subprocess.run,
) -> NetworkResolution:
    interface_ip, interface_network = interface_ipv4(interface, runner)
    gateway = default_gateway(interface, runner)
    neighbors = interface_neighbors(interface, runner)
    warnings = []
    sources = {}

    configured_monitor_ip = (configured_monitor_ip or "").strip()
    if configured_monitor_ip and interface_ip and configured_monitor_ip != interface_ip:
        warnings.append(
            f"XAI_IDS_MONITOR_IP={configured_monitor_ip} is stale; using detected "
            f"interface address {interface_ip} for this run."
        )
    monitor_ip = interface_ip or configured_monitor_ip or None
    sources["monitor_ip"] = "detected" if interface_ip else "env"

    configured_networks = _parse_networks(configured_allowlist)
    stale_allowlist = bool(
        configured_networks
        and interface_network
        and not any(
            interface_ip and ipaddress.ip_address(interface_ip) in network
            for network in configured_networks
        )
    )
    if stale_allowlist:
        warnings.append(
            f"XAI_IDS_CAPTURE_ALLOWLIST={','.join(map(str, configured_networks))} "
            f"is stale; using detected interface network {interface_network} for this run."
        )
    allowlist = (
        (interface_network,)
        if interface_network is not None and (not configured_networks or stale_allowlist)
        else configured_networks
    )
    sources["allowlist"] = "detected" if not configured_networks or stale_allowlist else "env"

    demo = _parse_hosts(demo_hosts)
    if monitor_ip:
        monitor_network = ipaddress.ip_network(f"{monitor_ip}/32")
        if monitor_network not in demo:
            demo = demo + (monitor_network,)
    sources["demo_hosts"] = "manual+detected" if demo_hosts else "detected"

    attackers = tuple(
        address for address in (str(value.network_address) for value in _parse_hosts(attacker_ips))
        if address != gateway and address != monitor_ip
    )
    sources["attacker_ips"] = "manual" if attacker_ips else "detected"
    return NetworkResolution(
        interface_ip=interface_ip,
        interface_network=interface_network,
        monitor_ip=monitor_ip,
        allowlist=allowlist,
        demo_hosts=demo,
        attacker_ips=attackers,
        gateway_ip=gateway,
        neighbors=tuple(
            address for address in neighbors
            if address not in {gateway, monitor_ip}
        ),
        sources=sources,
        warnings=tuple(warnings),
    )
