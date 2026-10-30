#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

load_env_file() {
    local env_file="$ROOT_DIR/.env"
    [[ -f "$env_file" ]] || return 0
    while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
        local line="${raw_line%$'\r'}"
        [[ -z "${line//[[:space:]]/}" ]] && continue
        [[ "$line" =~ ^[[:space:]]*# ]] && continue
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        line="${line#export }"
        [[ "$line" =~ ^([A-Za-z_][A-Za-z0-9_]*)[[:space:]]*=[[:space:]]*(.*)$ ]] || continue
        local key="${BASH_REMATCH[1]}"
        local value="${BASH_REMATCH[2]}"
        case "$key" in
            CAPTURE_INTERFACE|MONITOR_IP|ATTACKER_IPS|DEMO_HOSTS|CAPTURE_ALLOWLIST|\
            XAI_IDS_LIVE_CAPTURE_MODE|\
            XAI_IDS_CAPTURE_INTERFACE|XAI_IDS_MONITOR_IP|XAI_IDS_CAPTURE_BPF|\
            XAI_IDS_CAPTURE_PROMISCUOUS|\
            XAI_IDS_CAPTURE_ALLOWLIST|XAI_IDS_CAPTURE_DENYLIST|\
            XAI_IDS_CAPTURE_BROADCAST_CIDRS|XAI_IDS_DROP_PUBLIC|\
            XAI_IDS_DEMO_HOSTS|XAI_IDS_IOT_DEVICE_IPS|XAI_IDS_DEMO_HOSTS_ONLY|XAI_IDS_ATTACKER_IPS|\
            XAI_IDS_OOD_THRESHOLD|XAI_IDS_SOURCE_IP_WINDOWS|\
            XAI_IDS_SOURCE_WINDOW_PACKETS|XAI_IDS_SOURCE_WINDOW_SECONDS|\
            XAI_IDS_SCAN_DISTINCT_HOSTS|XAI_IDS_SCAN_DISTINCT_PORTS|\
            XAI_IDS_SCAN_WINDOW_SECONDS|XAI_IDS_SOURCE_ALERT_RATE_LIMIT|\
            XAI_IDS_SOURCE_ALERT_WINDOW_SECONDS|XAI_IDS_CAPTURE_STALL_SECONDS|\
            XAI_IDS_CAPTURE_MAX_RESTARTS|\
            XAI_IDS_CONFIDENCE_THRESHOLD) ;;
            *) continue ;;
        esac
        [[ -v "$key" ]] && continue
        value="${value#"${value%%[![:space:]]*}"}"
        value="${value%"${value##*[![:space:]]}"}"
        if [[ ${#value} -ge 2 ]]; then
            if [[ "${value:0:1}" == '"' && "${value: -1}" == '"' ]]; then
                value="${value:1:${#value}-2}"
            elif [[ "${value:0:1}" == "'" && "${value: -1}" == "'" ]]; then
                value="${value:1:${#value}-2}"
            fi
        fi
        export "$key=$value"
    done < "$env_file"
}

load_env_file

INTERFACE="${INTERFACE:-${CAPTURE_INTERFACE:-${XAI_IDS_CAPTURE_INTERFACE:-${1:-wlp8s0}}}}"
MONITOR_IP="${MONITOR_IP:-${XAI_IDS_MONITOR_IP:-}}"
DEMO_HOSTS="${DEMO_HOSTS:-${XAI_IDS_DEMO_HOSTS:-}}"
IOT_DEVICE_IPS="${XAI_IDS_IOT_DEVICE_IPS:-}"
ATTACKER_IPS="${ATTACKER_IPS:-${XAI_IDS_ATTACKER_IPS:-}}"
DEMO_HOSTS_ONLY="${XAI_IDS_DEMO_HOSTS_ONLY:-true}"
CAPTURE_ALLOWLIST="${CAPTURE_ALLOWLIST:-${XAI_IDS_CAPTURE_ALLOWLIST:-}}"
DROP_PUBLIC="${XAI_IDS_DROP_PUBLIC:-true}"
OOD_THRESHOLD="${XAI_IDS_OOD_THRESHOLD:-0.10}"
SOURCE_WINDOW_FLAG="${XAI_IDS_SOURCE_IP_WINDOWS:-false}"
SOURCE_WINDOW_PACKETS="${XAI_IDS_SOURCE_WINDOW_PACKETS:-10}"
SOURCE_WINDOW_SECONDS="${XAI_IDS_SOURCE_WINDOW_SECONDS:-2.0}"
SCAN_HOSTS="${XAI_IDS_SCAN_DISTINCT_HOSTS:-5}"
SCAN_PORTS="${XAI_IDS_SCAN_DISTINCT_PORTS:-10}"
SCAN_WINDOW_SECONDS="${XAI_IDS_SCAN_WINDOW_SECONDS:-2.0}"
SOURCE_ALERT_RATE_LIMIT="${XAI_IDS_SOURCE_ALERT_RATE_LIMIT:-20}"
SOURCE_ALERT_WINDOW_SECONDS="${XAI_IDS_SOURCE_ALERT_WINDOW_SECONDS:-60.0}"
CONFIDENCE_THRESHOLD="${XAI_IDS_CONFIDENCE_THRESHOLD:-0.70}"
SKIP_CAPABILITY_CHECK="${XAI_IDS_SKIP_CAPABILITY_CHECK:-false}"
LIVE_CAPTURE_MODE="${XAI_IDS_LIVE_CAPTURE_MODE:-false}"
if ! ip link show dev "$INTERFACE" >/dev/null 2>&1; then
    printf 'ERROR: capture interface %s does not exist.\n' "$INTERFACE" >&2
    exit 1
fi
if ! ip link show dev "$INTERFACE" | grep -Eq 'state (UP|UNKNOWN)'; then
    printf 'ERROR: interface %s is not up.\n' "$INTERFACE" >&2
    exit 1
fi

IPV4_LINE="$(ip -4 -o addr show dev "$INTERFACE" 2>/dev/null | awk '{print $4}' | head -n 1)"
if [[ -z "$IPV4_LINE" ]]; then
    printf 'ERROR: no IPv4 address is assigned to %s.\n' "$INTERFACE" >&2
    exit 1
fi
IPV4_ADDRESS="${IPV4_LINE%/*}"
IPV4_SUBNET="${IPV4_LINE#*/}"

printf 'Interface: %s\n' "$INTERFACE"
printf 'IPv4: %s\n' "$IPV4_ADDRESS"
printf 'Subnet: %s/%s\n' "$IPV4_ADDRESS" "$IPV4_SUBNET"

if [[ -z "$MONITOR_IP" ]]; then
    MONITOR_IP="$IPV4_ADDRESS"
    printf 'Monitor IP: %s (detected)\n' "$MONITOR_IP"
elif [[ "$MONITOR_IP" != "$IPV4_ADDRESS" ]]; then
    printf 'WARNING: XAI_IDS_MONITOR_IP=%s is stale; using detected %s for this run.\n' \
        "$MONITOR_IP" "$IPV4_ADDRESS" >&2
    MONITOR_IP="$IPV4_ADDRESS"
fi
NEIGHBORS="$(ip neigh show dev "$INTERFACE" 2>/dev/null || true)"

VENV_PYTHON="${XAI_IDS_PYTHON:-$ROOT_DIR/venv/bin/python}"
if [[ ! -x "$VENV_PYTHON" ]]; then
    VENV_PYTHON="$(readlink -f "$ROOT_DIR/venv/bin/python" 2>/dev/null || true)"
fi
if [[ -z "$VENV_PYTHON" || ! -x "$VENV_PYTHON" ]]; then
    printf 'ERROR: project venv interpreter not found at %s.\n' "$ROOT_DIR/venv/bin/python" >&2
    exit 1
fi
printf 'Interpreter used: %s\n' "$VENV_PYTHON"
RESOLVED_VENV_PYTHON="$(readlink -f "$VENV_PYTHON")"
if ! NETWORK_CIDR="$("$VENV_PYTHON" -c \
    'import ipaddress, sys; print(ipaddress.ip_interface(sys.argv[1]).network)' \
    "$IPV4_LINE" 2>/dev/null)"; then
    printf 'ERROR: could not determine the IPv4 subnet for capture interface %s.\n' \
        "$INTERFACE" >&2
    exit 1
fi
printf 'Network: %s\n' "$NETWORK_CIDR"
if [[ -z "$CAPTURE_ALLOWLIST" ]]; then
    CAPTURE_ALLOWLIST="$NETWORK_CIDR"
    printf 'Effective capture allowlist: %s (derived from interface)\n' "$CAPTURE_ALLOWLIST"
else
    set +e
    CAPTURE_ALLOWLIST="$CAPTURE_ALLOWLIST" IPV4_ADDRESS="$IPV4_ADDRESS" python3 - <<'PY'
import ipaddress, os, sys
try:
    networks = [ipaddress.ip_network(item.strip(), strict=False) for item in os.environ["CAPTURE_ALLOWLIST"].split(",") if item.strip()]
except ValueError:
    raise SystemExit(2)
raise SystemExit(0 if any(ipaddress.ip_address(os.environ["IPV4_ADDRESS"]) in network for network in networks) else 1)
PY
    allowlist_status=$?
    set -e
    if [[ "$allowlist_status" -eq 1 ]]; then
        printf 'WARNING: XAI_IDS_CAPTURE_ALLOWLIST=%s is stale; using detected %s for this run.\n' \
            "$CAPTURE_ALLOWLIST" "$NETWORK_CIDR" >&2
        CAPTURE_ALLOWLIST="$NETWORK_CIDR"
    fi
fi
PROTECTED_TARGETS="$IOT_DEVICE_IPS"
if [[ -z "$PROTECTED_TARGETS" ]]; then
    PROTECTED_TARGETS="${DEMO_HOSTS:-$MONITOR_IP}"
fi
printf 'Protected target IPs: %s\n' "$PROTECTED_TARGETS"
printf 'Detection coverage: LAN host discovery and protected-target port scans.\n'
printf 'This preflight does not initiate scans.\n'

CAPABILITY_OK=true
if [[ "${SKIP_CAPABILITY_CHECK,,}" =~ ^(true|1|yes|on)$ ]]; then
    printf 'Capability check: skipped by XAI_IDS_SKIP_CAPABILITY_CHECK.\n'
else
    if [[ $EUID -eq 0 ]]; then
        printf 'Capability check: root user; cap_net_raw is allowed.\n'
        printf 'Resolved capability path: %s\n' "$VENV_PYTHON"
    else
        if command -v getcap >/dev/null 2>&1; then
            CAP_LINE="$(getcap "$RESOLVED_VENV_PYTHON" 2>/dev/null || true)"
            if [[ -n "$CAP_LINE" ]]; then
                CAP_PATH="${CAP_LINE%% *}"
                printf 'Capability check: %s has cap_net_raw.\n' "$VENV_PYTHON"
                printf 'Resolved capability path: %s\n' "$CAP_PATH"
                if [[ "$CAP_PATH" != "$RESOLVED_VENV_PYTHON" ]]; then
                    printf 'WARN: capability was found on %s rather than the resolved venv interpreter %s.\n' "$CAP_PATH" "$RESOLVED_VENV_PYTHON" >&2
                    printf 'Cleanup: run scripts/revoke_capture.sh after retiring the legacy capability.\n' >&2
                elif [[ "$RESOLVED_VENV_PYTHON" != "$ROOT_DIR"/* ]]; then
                    printf 'WARN: venv interpreter resolves outside the project to %s; capability applies to that shared interpreter.\n' "$RESOLVED_VENV_PYTHON" >&2
                fi
            else
                printf 'ERROR: %s does not have cap_net_raw.\n' "$VENV_PYTHON" >&2
                printf 'Use the provided non-root systemd unit or Docker NET_RAW-only option for live capture.\n' >&2
                CAPABILITY_OK=false
            fi
        else
            printf 'ERROR: getcap is not installed, so capability cannot be verified.\n' >&2
            printf 'Use the provided non-root systemd unit or Docker NET_RAW-only option for live capture.\n' >&2
            CAPABILITY_OK=false
        fi
    fi
fi

printf 'Demo hosts allowlist: %s\n' "${DEMO_HOSTS:-<none>}"
printf 'Monitor IP: %s\n' "$MONITOR_IP"
printf 'Live capture mode: %s\n' "$LIVE_CAPTURE_MODE"
printf 'Demo hosts only: %s\n' "$DEMO_HOSTS_ONLY"
printf 'Capture allowlist: %s\n' "${CAPTURE_ALLOWLIST:-<none>}"
printf 'Drop public endpoints: %s\n' "$DROP_PUBLIC"
printf 'OOD threshold: %s\n' "$OOD_THRESHOLD"
printf 'Source-IP window enabled: %s\n' "$SOURCE_WINDOW_FLAG"
printf 'Source-IP window packets: %s\n' "$SOURCE_WINDOW_PACKETS"
printf 'Source-IP window seconds: %s\n' "$SOURCE_WINDOW_SECONDS"
printf 'Scan heuristic distinct hosts: %s\n' "$SCAN_HOSTS"
printf 'Scan heuristic distinct ports: %s\n' "$SCAN_PORTS"
printf 'Scan heuristic window seconds: %s\n' "$SCAN_WINDOW_SECONDS"
printf 'Per-source ML alert limit: %s per %s seconds\n' \
    "$SOURCE_ALERT_RATE_LIMIT" "$SOURCE_ALERT_WINDOW_SECONDS"
printf 'Confidence review threshold: %s\n' "$CONFIDENCE_THRESHOLD"

printf 'INFO: A Wi-Fi client usually cannot see unicast traffic exchanged by other clients; use an in-path or mirrored capture topology for that traffic.\n'
printf 'INFO: The capture allowlist must include the protected target or the LAN subnet used for host discovery.\n'

DEMO_HOSTS_ONLY="$DEMO_HOSTS_ONLY" MONITOR_IP="$MONITOR_IP" \
DEMO_HOSTS="$DEMO_HOSTS" IOT_DEVICE_IPS="$IOT_DEVICE_IPS" \
ATTACKER_IPS="$ATTACKER_IPS" \
"$VENV_PYTHON" - <<'PY'
import ipaddress
import os
import sys

attacker_text = os.environ.get("ATTACKER_IPS", "").strip()
attackers = [value.strip() for value in attacker_text.split(",") if value.strip()]
demo_text = os.environ.get("DEMO_HOSTS", "").strip()
iot_text = os.environ.get("IOT_DEVICE_IPS", "").strip()

try:
    attacker_addresses = {ipaddress.ip_address(value) for value in attackers}
    monitor = ipaddress.ip_address(os.environ["MONITOR_IP"])
    demo_addresses = {ipaddress.ip_address(value.strip()) for value in demo_text.split(",") if value.strip()}
    iot_addresses = {ipaddress.ip_address(value.strip()) for value in iot_text.split(",") if value.strip()}
except ValueError as exc:
    print(f"ERROR: attacker, demo-host, and IoT target values must be single IP addresses, not CIDRs: {exc}", file=sys.stderr)
    raise SystemExit(1)

demo_only = os.environ.get("DEMO_HOSTS_ONLY", "").lower() in {"true", "1", "yes", "on"}
if demo_only and not (iot_addresses or demo_addresses or monitor):
    print("ERROR: Demo hosts only is enabled but no protected or demo host IPs are configured.", file=sys.stderr)
    raise SystemExit(1)
PY

if [[ "$CAPABILITY_OK" != true ]]; then
    printf 'ERROR: live capture preflight cannot sniff without cap_net_raw.\n' >&2
    exit 1
fi

INTERFACE="$INTERFACE" MONITOR_IP="$MONITOR_IP" \
IOT_DEVICE_IPS="$IOT_DEVICE_IPS" DEMO_HOSTS="$DEMO_HOSTS" \
ATTACKER_IPS="$ATTACKER_IPS" NEIGHBORS="$NEIGHBORS" \
"$VENV_PYTHON" - <<'PY'
from __future__ import annotations
import ipaddress
import os

try:
    from scapy.all import sniff
except Exception as exc:  # pragma: no cover
    print(f'ERROR: Scapy is unavailable: {exc}', flush=True)
    raise SystemExit(1)

iface = os.environ.get('INTERFACE', 'wlp8s0')
targets_text = os.environ.get("IOT_DEVICE_IPS", "").strip()
if not targets_text:
    targets_text = os.environ.get("DEMO_HOSTS", "").strip() or os.environ.get("MONITOR_IP", "")
targets = {
    str(ipaddress.ip_address(value.strip()))
    for value in targets_text.split(",")
    if value.strip()
}
attackers = {
    str(ipaddress.ip_address(value.strip()))
    for value in os.environ.get("ATTACKER_IPS", "").split(",")
    if value.strip()
}
seen = {
    "packets": 0,
    "target_packets": {target: 0 for target in targets},
    "arp_from_attacker": 0,
    "arp_requests_by_source": {},
}

def _predicate(packet):
    from scapy.layers.l2 import ARP
    from scapy.layers.inet import IP
    from scapy.layers.inet6 import IPv6
    seen['packets'] += 1
    arp = packet.getlayer(ARP)
    if arp is not None:
        sender = str(getattr(arp, "psrc", ""))
        destination = str(getattr(arp, "pdst", ""))
        if int(getattr(arp, "op", 0) or 0) == 1:
            by_source = seen["arp_requests_by_source"]
            by_source[sender] = by_source.get(sender, 0) + 1
            if sender in attackers:
                seen["arp_from_attacker"] += 1
        for target in targets:
            if sender == target or destination == target:
                seen["target_packets"][target] += 1
    ip = packet.getlayer(IP) or packet.getlayer(IPv6)
    if ip is not None:
        for target in targets:
            if str(ip.src) == target or str(ip.dst) == target:
                seen["target_packets"][target] += 1
    return None

try:
    sniff(iface=iface, timeout=10, prn=_predicate, store=False)
except Exception as exc:
    print(f'ERROR: 10-second live sniff failed on {iface}: {exc}', flush=True)
    raise SystemExit(1)

print(f"Packets seen in 10s: {seen['packets']}")
for target, count in seen["target_packets"].items():
    if count:
        print(f"Target visibility: visible — {count} packets to/from {target} in 10 seconds.")
    else:
        print(
            f"Target visibility: NOT VISIBLE: no packets to/from {target} seen in 10 seconds. "
            "Likely causes: Wi-Fi client isolation, unicast traffic between other clients, "
            "or capture not running in the traffic path."
        )
print(f"ARP requests seen from configured attacker IPs: {seen['arp_from_attacker']}")
if seen["arp_requests_by_source"]:
    summary = ", ".join(
        f"{source}: {count}"
        for source, count in sorted(seen["arp_requests_by_source"].items())
    )
    print(f"ARP request counts by source IP: {summary}")
else:
    print("ARP request counts by source IP: none seen")
neighbor_text = os.environ.get("NEIGHBORS", "")
neighbor_ips = set()
for line in neighbor_text.splitlines():
    fields = line.split()
    if fields:
        try:
            neighbor_ips.add(str(ipaddress.ip_address(fields[0])))
        except ValueError:
            pass
for target in targets:
    in_neighbors = target in neighbor_ips
    visible = seen["target_packets"][target] > 0
    if target == os.environ.get("MONITOR_IP"):
        topology = (
            "Topology (a): protected target is this monitor itself; "
            + ("target traffic is visible in the sniff." if visible else "no target frame was observed.")
        )
    elif visible:
        topology = (
            "capture sees target traffic; the IDS is on-device/in-path or using a "
            "mirror/monitor-mode feed (the sniff cannot distinguish these)."
        )
    elif in_neighbors:
        topology = (
            "target is in the neighbor table but its traffic was not visible; "
            "L2 adjacency alone does not prove monitoring-path visibility."
        )
    else:
        topology = (
            "target is absent from the neighbor table and no target frames were seen; "
            "the monitor is likely not in the traffic path."
        )
    print(f"Topology assessment for {target}: {topology}")
PY
