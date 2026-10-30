#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
printf 'Readiness check: scripts/demo_ready.sh | capture cleanup: scripts/revoke_capture.sh\n' >&2

load_env_file() {
    local env_file="$ROOT_DIR/.env"
    [[ -f "$env_file" ]] || return 0
    while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
        local line="${raw_line%$'\r'}"
        [[ -z "${line//[[:space:]]/}" ]] && continue
        [[ "$line" =~ ^[[:space:]]*# ]] && continue
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line#export }"
        line="${line#"${line%%[![:space:]]*}"}"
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
            XAI_IDS_BRUTE_FORCE_THRESHOLD|XAI_IDS_BRUTE_FORCE_WINDOW_SECONDS|\
            XAI_IDS_FLOOD_THRESHOLD|XAI_IDS_FLOOD_WINDOW_SECONDS|\
            XAI_IDS_FLOOD_SOURCE_THRESHOLD|XAI_IDS_SLOWLORIS_THRESHOLD|\
            XAI_IDS_SLOWLORIS_WINDOW_SECONDS|XAI_IDS_SLOWLORIS_MIN_OPEN_SECONDS|\
            XAI_IDS_ARP_SPOOF_THRESHOLD|XAI_IDS_ARP_SPOOF_WINDOW_SECONDS|\
            XAI_IDS_VULNERABILITY_SCAN_THRESHOLD|\
            XAI_IDS_VULNERABILITY_SCAN_WINDOW_SECONDS|XAI_IDS_OS_SCAN_THRESHOLD|\
            XAI_IDS_SOURCE_ALERT_WINDOW_SECONDS|XAI_IDS_CAPTURE_STALL_SECONDS|\
            XAI_IDS_CAPTURE_MAX_RESTARTS|\
            XAI_IDS_LIVE_MODEL_PATH|\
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

if (($# > 0)); then
    printf 'Usage: %s\n' "$0" >&2
    exit 2
fi

print_live_capture_status() {
    local capture_interface="${CAPTURE_INTERFACE:-${XAI_IDS_CAPTURE_INTERFACE:-wlp8s0}}"
    local demo_hosts="${DEMO_HOSTS:-${XAI_IDS_DEMO_HOSTS:-}}"
    local demo_hosts_only="${XAI_IDS_DEMO_HOSTS_ONLY:-true}"
    local drop_public="${XAI_IDS_DROP_PUBLIC:-true}"
    local ood_threshold="${XAI_IDS_OOD_THRESHOLD:-0.10}"
    local scan_hosts="${XAI_IDS_SCAN_DISTINCT_HOSTS:-5}"
    local scan_ports="${XAI_IDS_SCAN_DISTINCT_PORTS:-10}"
    local scan_window="${XAI_IDS_SCAN_WINDOW_SECONDS:-2.0}"
    local source_alert_limit="${XAI_IDS_SOURCE_ALERT_RATE_LIMIT:-20}"
    local source_alert_window="${XAI_IDS_SOURCE_ALERT_WINDOW_SECONDS:-60.0}"

    printf '\nEffective live-capture settings:\n'
    printf '  interface: %s\n' "$capture_interface"
    printf '  demo hosts: %s\n' "${demo_hosts:-<none>}"
    printf '  demo-hosts-only: %s\n' "$demo_hosts_only"
    printf '  drop-public: %s\n' "$drop_public"
    printf '  OOD threshold: %s\n' "$ood_threshold"
    printf '  scan distinct hosts: %s\n' "$scan_hosts"
    printf '  scan distinct ports: %s\n' "$scan_ports"
    printf '  scan window seconds: %s\n' "$scan_window"
    printf '  per-source ML alert limit: %s per %s seconds\n' \
        "$source_alert_limit" "$source_alert_window"

    if [[ "${demo_hosts_only,,}" =~ ^(true|1|yes|on)$ && -z "$demo_hosts" ]]; then
        printf 'WARNING: demo-hosts-only is enabled but the allowlist is empty; live capture will be filtered to no demo hosts.\n' >&2
    fi
}

load_env_file
unset XAI_IDS_DASHBOARD_PASSWORD_HASH
capture_interface="${CAPTURE_INTERFACE:-${XAI_IDS_CAPTURE_INTERFACE:-wlp8s0}}"
ipv4_line="$(ip -4 -o addr show dev "$capture_interface" 2>/dev/null | awk 'NR == 1 {print $4}' || true)"
if [[ -n "$ipv4_line" ]]; then
    resolver_python="$ROOT_DIR/venv/bin/python"
    [[ -x "$resolver_python" ]] || resolver_python="$(command -v python3 || command -v python)"
    detected_ip="${ipv4_line%/*}"
    detected_network="$("$resolver_python" -c \
        'import ipaddress,sys; print(ipaddress.ip_interface(sys.argv[1]).network)' \
        "$ipv4_line")"
    if [[ -z "${XAI_IDS_MONITOR_IP:-}" ]]; then
        export XAI_IDS_MONITOR_IP="$detected_ip"
    elif [[ "$XAI_IDS_MONITOR_IP" != "$detected_ip" ]]; then
        printf 'WARNING: XAI_IDS_MONITOR_IP=%s is stale; using detected %s for this run.\n' \
            "$XAI_IDS_MONITOR_IP" "$detected_ip" >&2
        export XAI_IDS_MONITOR_IP="$detected_ip"
    fi
    if [[ -z "${XAI_IDS_CAPTURE_ALLOWLIST:-}" ]]; then
        export XAI_IDS_CAPTURE_ALLOWLIST="$detected_network"
    else
        if ! "$resolver_python" - "$XAI_IDS_CAPTURE_ALLOWLIST" "$detected_ip" <<'PY'
import ipaddress, sys
networks = [ipaddress.ip_network(item.strip(), strict=False) for item in sys.argv[1].split(",") if item.strip()]
raise SystemExit(0 if any(ipaddress.ip_address(sys.argv[2]) in network for network in networks) else 1)
PY
        then
            printf 'WARNING: XAI_IDS_CAPTURE_ALLOWLIST=%s is stale; using detected %s for this run.\n' \
                "$XAI_IDS_CAPTURE_ALLOWLIST" "$detected_network" >&2
            export XAI_IDS_CAPTURE_ALLOWLIST="$detected_network"
        fi
    fi
fi
printf '%s\n' \
    'WARNING: Dashboard login is disabled. Restrict network access to trusted users.' \
    >&2

if [[ "${XAI_IDS_PRINT_LIVE_CAPTURE_STATUS:-0}" =~ ^(1|true|yes|on)$ ]]; then
    print_live_capture_status
fi

exec ./venv/bin/streamlit run dashboard/app.py --server.port 8501
