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
            XAI_IDS_DASHBOARD_PASSWORD_HASH|XAI_IDS_LIVE_CAPTURE_MODE|\
            XAI_IDS_CAPTURE_INTERFACE|XAI_IDS_MONITOR_IP|XAI_IDS_CAPTURE_BPF|\
            XAI_IDS_CAPTURE_ALLOWLIST|XAI_IDS_CAPTURE_DENYLIST|\
            XAI_IDS_CAPTURE_BROADCAST_CIDRS|XAI_IDS_DROP_PUBLIC|\
            XAI_IDS_DEMO_HOSTS|XAI_IDS_DEMO_HOSTS_ONLY|XAI_IDS_ATTACKER_IPS|\
            XAI_IDS_OOD_THRESHOLD|XAI_IDS_SOURCE_IP_WINDOWS|\
            XAI_IDS_SOURCE_WINDOW_PACKETS|XAI_IDS_SOURCE_WINDOW_SECONDS|\
            XAI_IDS_SCAN_DISTINCT_HOSTS|XAI_IDS_SCAN_DISTINCT_PORTS|\
            XAI_IDS_SCAN_WINDOW_SECONDS|XAI_IDS_CONFIDENCE_THRESHOLD) ;;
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

show_setcap=0
reset_password=0
for arg in "$@"; do
    case "$arg" in
        --setcap) show_setcap=1 ;;
        --reset-password) reset_password=1 ;;
        *)
            printf 'Usage: %s [--setcap] [--reset-password]\n' "$0" >&2
            exit 2
            ;;
    esac
done

if [[ "$reset_password" -eq 1 && ! -t 0 ]]; then
    printf '%s\n' '--reset-password requires an interactive terminal.' >&2
    exit 1
fi

if [[ "$reset_password" -eq 1 ]]; then
    if [[ -n "${XAI_IDS_DASHBOARD_PASSWORD_HASH:-}" ]]; then
        printf '%s\n' \
            'Warning: exported XAI_IDS_DASHBOARD_PASSWORD_HASH overrides .env. Run `unset XAI_IDS_DASHBOARD_PASSWORD_HASH` in this shell before future launches.' \
            >&2
    fi

    reset_tmp=""
    cleanup_reset() {
        if [[ -n "${reset_tmp:-}" && -e "$reset_tmp" ]]; then
            rm -f -- "$reset_tmp"
        fi
        unset password confirmation password_hash reset_tmp
    }
    trap cleanup_reset EXIT

    if ! IFS= read -r -s -p 'New dashboard password: ' password; then
        printf '\nCould not read the password.\n' >&2
        exit 1
    fi
    printf '\n' >&2
    if ! IFS= read -r -s -p 'Confirm dashboard password: ' confirmation; then
        printf '\nCould not read the confirmation.\n' >&2
        exit 1
    fi
    printf '\n' >&2
    if [[ -z "$password" || -z "$confirmation" ]]; then
        printf '%s\n' 'Password and confirmation must not be empty.' >&2
        exit 1
    fi
    if [[ "$password" != "$confirmation" ]]; then
        printf '%s\n' 'Passwords do not match; .env was not changed.' >&2
        exit 1
    fi

    password_hash="$(printf '%s' "$password" | sha256sum | cut -d ' ' -f 1)"
    unset password confirmation

    reset_tmp="$(mktemp "$ROOT_DIR/.env.XXXXXX")"
    chmod 600 "$reset_tmp"
    if [[ -f .env ]]; then
        while IFS= read -r line || [[ -n "$line" ]]; do
            if [[ "$line" =~ ^[[:space:]]*(export[[:space:]]+)?XAI_IDS_DASHBOARD_PASSWORD_HASH[[:space:]]*= ]]; then
                continue
            fi
            printf '%s\n' "$line" >> "$reset_tmp"
        done < .env
    fi
    printf 'XAI_IDS_DASHBOARD_PASSWORD_HASH=%s\n' "$password_hash" >> "$reset_tmp"
    chmod 600 "$reset_tmp"
    mv -- "$reset_tmp" .env
    reset_tmp=""
    chmod 600 .env
    export XAI_IDS_DASHBOARD_PASSWORD_HASH="$password_hash"
    unset password_hash
    printf '%s\n' 'Dashboard password hash updated in .env.' >&2
fi

if [[ "$show_setcap" -eq 1 ]]; then
    printf '%s\n' 'sudo setcap cap_net_raw,cap_net_admin=eip "$(readlink -f ./venv/bin/python)"'
fi

print_live_capture_status() {
    local capture_interface="${XAI_IDS_CAPTURE_INTERFACE:-wlp8s0}"
    local demo_hosts="${XAI_IDS_DEMO_HOSTS:-}"
    local demo_hosts_only="${XAI_IDS_DEMO_HOSTS_ONLY:-false}"
    local drop_public="${XAI_IDS_DROP_PUBLIC:-false}"
    local ood_threshold="${XAI_IDS_OOD_THRESHOLD:-0.10}"
    local scan_hosts="${XAI_IDS_SCAN_DISTINCT_HOSTS:-5}"
    local scan_ports="${XAI_IDS_SCAN_DISTINCT_PORTS:-10}"
    local scan_window="${XAI_IDS_SCAN_WINDOW_SECONDS:-2.0}"

    printf '\nEffective live-capture settings:\n'
    printf '  interface: %s\n' "$capture_interface"
    printf '  demo hosts: %s\n' "${demo_hosts:-<none>}"
    printf '  demo-hosts-only: %s\n' "$demo_hosts_only"
    printf '  drop-public: %s\n' "$drop_public"
    printf '  OOD threshold: %s\n' "$ood_threshold"
    printf '  scan distinct hosts: %s\n' "$scan_hosts"
    printf '  scan distinct ports: %s\n' "$scan_ports"
    printf '  scan window seconds: %s\n' "$scan_window"

    if [[ "${demo_hosts_only,,}" =~ ^(true|1|yes|on)$ && -z "$demo_hosts" ]]; then
        printf 'WARNING: demo-hosts-only is enabled but the allowlist is empty; live capture will be filtered to no demo hosts.\n' >&2
    fi
}

load_env_file

if [[ "${XAI_IDS_PRINT_LIVE_CAPTURE_STATUS:-0}" =~ ^(1|true|yes|on)$ ]]; then
    print_live_capture_status
fi

if [[ -z "${XAI_IDS_DASHBOARD_PASSWORD_HASH:-}" ]]; then
    if [[ -t 0 ]]; then
        IFS= read -r -s -p 'Dashboard password: ' password
        printf '\n' >&2
        if [[ -z "$password" ]]; then
            printf 'Dashboard password cannot be empty.\n' >&2
            exit 1
        fi
        XAI_IDS_DASHBOARD_PASSWORD_HASH="$(printf '%s' "$password" | sha256sum | cut -d ' ' -f 1)"
        unset password
        export XAI_IDS_DASHBOARD_PASSWORD_HASH
    else
        printf '%s\n' \
            'Dashboard authentication is not configured. Set XAI_IDS_DASHBOARD_PASSWORD_HASH in the environment or gitignored .env file.' \
            >&2
        exit 1
    fi
fi

exec ./venv/bin/streamlit run dashboard/app.py --server.port 8501
