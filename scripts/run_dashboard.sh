#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
printf 'Readiness check: scripts/demo_ready.sh | capture cleanup: scripts/revoke_capture.sh\n' >&2

is_weak_password_hash() {
    case "${1,,}" in
        e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855|\
        5e884898da28047151d0e56f8dc6292773603d0d6aabbdd62a11ef721d1542d8|\
        8c6976e5b5410415bde908bd4dee15dfb167a9c873fc4bb8a81f6f2ab448a918|\
        240be518fabd2724ddb6f04eeb1da5967448d7e831c08c8fa822809f74c720a9|\
        2bb80d537b1da3e38bd30361aa855686bde0eacd7162fef6a25fe97bf527a25b|\
        66cd9688a2ae068244ea01e70f0e230f5623b7fa4cdecb65070a09ec06452262)
            return 0
            ;;
        *) return 1 ;;
    esac
}

validate_dashboard_password() {
    local password_value="$1"
    local digest
    if (( ${#password_value} < 12 )); then
        printf '%s\n' 'Dashboard password must be at least 12 characters.' >&2
        return 1
    fi
    digest="$(printf '%s' "$password_value" | sha256sum | cut -d ' ' -f 1)"
    if is_weak_password_hash "$digest"; then
        printf '%s\n' 'A weak or default dashboard password is not allowed.' >&2
        return 1
    fi
}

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
            XAI_IDS_CAPTURE_PROMISCUOUS|\
            XAI_IDS_CAPTURE_ALLOWLIST|XAI_IDS_CAPTURE_DENYLIST|\
            XAI_IDS_CAPTURE_BROADCAST_CIDRS|XAI_IDS_DROP_PUBLIC|\
            XAI_IDS_DEMO_HOSTS|XAI_IDS_IOT_DEVICE_IPS|XAI_IDS_DEMO_HOSTS_ONLY|XAI_IDS_ATTACKER_IPS|\
            XAI_IDS_OOD_THRESHOLD|XAI_IDS_SOURCE_IP_WINDOWS|\
            XAI_IDS_SOURCE_WINDOW_PACKETS|XAI_IDS_SOURCE_WINDOW_SECONDS|\
            XAI_IDS_SCAN_DISTINCT_HOSTS|XAI_IDS_SCAN_DISTINCT_PORTS|\
            XAI_IDS_SCAN_WINDOW_SECONDS|XAI_IDS_SOURCE_ALERT_RATE_LIMIT|\
            XAI_IDS_SOURCE_ALERT_WINDOW_SECONDS|XAI_IDS_CAPTURE_STALL_SECONDS|\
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

reset_password=0
for arg in "$@"; do
    case "$arg" in
        --reset-password) reset_password=1 ;;
        *)
            printf 'Usage: %s [--reset-password]\n' "$0" >&2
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
    validate_dashboard_password "$password" || exit 1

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

print_live_capture_status() {
    local capture_interface="${XAI_IDS_CAPTURE_INTERFACE:-wlp8s0}"
    local demo_hosts="${XAI_IDS_DEMO_HOSTS:-}"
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

if [[ -n "${XAI_IDS_DASHBOARD_PASSWORD_HASH:-}" ]]; then
    if [[ ! "$XAI_IDS_DASHBOARD_PASSWORD_HASH" =~ ^[[:xdigit:]]{64}$ ]]; then
        printf '%s\n' 'Dashboard password hash must be a 64-character SHA-256 hex digest.' >&2
        exit 1
    fi
    if is_weak_password_hash "$XAI_IDS_DASHBOARD_PASSWORD_HASH"; then
        printf '%s\n' 'A weak or default dashboard password hash is not allowed.' >&2
        exit 1
    fi
fi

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
        validate_dashboard_password "$password" || exit 1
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
