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
        line="${line#export }"
        line="${line#"${line%%[![:space:]]*}"}"
        [[ "$line" =~ ^([A-Za-z_][A-Za-z0-9_]*)[[:space:]]*=[[:space:]]*(.*)$ ]] || continue
        local key="${BASH_REMATCH[1]}"
        local value="${BASH_REMATCH[2]}"
        case "$key" in
            XAI_IDS_LIVE_CAPTURE_MODE|XAI_IDS_CAPTURE_INTERFACE|\
            XAI_IDS_CAPTURE_PROMISCUOUS|\
            XAI_IDS_MONITOR_IP|XAI_IDS_CAPTURE_ALLOWLIST|XAI_IDS_DEMO_HOSTS|\
            XAI_IDS_DEMO_HOSTS_ONLY|XAI_IDS_DROP_PUBLIC|XAI_IDS_OOD_THRESHOLD|\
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

load_env_file
unset XAI_IDS_DASHBOARD_PASSWORD_HASH XAI_IDS_SKIP_CAPABILITY_CHECK

interface="${INTERFACE:-${XAI_IDS_CAPTURE_INTERFACE:-wlp8s0}}"
monitor_ip="${XAI_IDS_MONITOR_IP:-}"
if [[ -z "$monitor_ip" ]] && command -v ip >/dev/null 2>&1; then
    ipv4_line="$(ip -4 -o addr show dev "$interface" 2>/dev/null | awk 'NR == 1 {print $4}')"
    monitor_ip="${ipv4_line%/*}"
fi
monitor_ip="${monitor_ip:-<unknown>}"
demo_hosts="${XAI_IDS_DEMO_HOSTS:-<none>}"
demo_hosts_only="${XAI_IDS_DEMO_HOSTS_ONLY:-true}"
drop_public="${XAI_IDS_DROP_PUBLIC:-true}"
ood_threshold="${XAI_IDS_OOD_THRESHOLD:-0.10}"
scan_hosts="${XAI_IDS_SCAN_DISTINCT_HOSTS:-5}"
scan_ports="${XAI_IDS_SCAN_DISTINCT_PORTS:-10}"
scan_window="${XAI_IDS_SCAN_WINDOW_SECONDS:-2.0}"
source_alert_limit="${XAI_IDS_SOURCE_ALERT_RATE_LIMIT:-20}"
source_alert_window="${XAI_IDS_SOURCE_ALERT_WINDOW_SECONDS:-60.0}"
confidence_threshold="${XAI_IDS_CONFIDENCE_THRESHOLD:-0.70}"

printf 'Effective demo settings:\n'
printf '  interface: %s\n' "$interface"
printf '  monitor IP: %s\n' "$monitor_ip"
printf '  demo hosts: %s\n' "$demo_hosts"
printf '  demo-hosts-only: %s\n' "$demo_hosts_only"
printf '  drop-public: %s\n' "$drop_public"
printf '  OOD threshold: %s\n' "$ood_threshold"
printf '  scan distinct hosts: %s\n' "$scan_hosts"
printf '  scan distinct ports: %s\n' "$scan_ports"
printf '  scan window seconds: %s\n' "$scan_window"
printf '  per-source ML alert limit: %s per %s seconds\n' \
    "$source_alert_limit" "$source_alert_window"
printf '  confidence review threshold: %s\n' "$confidence_threshold"

counter_label='N flows withheld (out-of-distribution or low confidence)'
if grep -Fq "${counter_label}" "$ROOT_DIR/dashboard/app.py"; then
    printf '  withheld-flows counter: confirmed (%s)\n' "$counter_label"
    ui_ready=true
else
    printf '  withheld-flows counter: NOT CONFIRMED\n'
    ui_ready=false
fi

baseline_report="${XAI_IDS_BENIGN_CALIBRATION_REPORT:-}"
baseline_ready=false
if [[ -z "$baseline_report" ]]; then
    printf '  benign baseline: NOT PROVIDED (set XAI_IDS_BENIGN_CALIBRATION_REPORT)\n'
elif [[ ! -f "$baseline_report" ]]; then
    printf '  benign baseline: report not found\n'
else
    set +e
    "$ROOT_DIR/venv/bin/python" -c \
        'import json,sys; d=json.load(open(sys.argv[1], encoding="utf-8")); raise SystemExit(0 if d.get("demo_ready") is True and d.get("guarded_attack_alerts") == 0 else 1)' \
        "$baseline_report"
    baseline_status=$?
    set -e
    if [[ "$baseline_status" -eq 0 ]]; then
        baseline_ready=true
        printf '  benign baseline: passed (no guarded attack classes)\n'
    else
        printf '  benign baseline: FAILED (attack class fired or report is incomplete)\n'
    fi
fi

set +e
preflight_output="$(bash "$ROOT_DIR/scripts/check_live_capture.sh" 2>&1)"
preflight_status=$?
set -e
printf '%s\n' "$preflight_output" \
    | sed -E '/XAI_IDS_DASHBOARD_PASSWORD_HASH/d; /^One-time fix:/d'

verdict=""
if [[ "$ui_ready" != true ]]; then
    verdict='DEMO NOT READY: sidebar defaults or withheld-flows counter are not confirmed'
elif [[ "$baseline_ready" != true ]]; then
    verdict='DEMO NOT READY: benign baseline is missing or failed'
elif [[ "$preflight_status" -eq 0 ]]; then
    verdict='DEMO READY'
else
    error_lines="$(printf '%s\n' "$preflight_output" | grep '^ERROR:' || true)"
    other_errors="$(printf '%s\n' "$error_lines" | grep -Ev \
        '^ERROR: .*does not have cap_net_raw\.$|^ERROR: live capture preflight cannot sniff without cap_net_raw\.$' || true)"
    if [[ -z "$other_errors" ]] \
        && printf '%s\n' "$preflight_output" | grep -Fq 'does not have cap_net_raw.'; then
        verdict='DEMO NOT READY: configure the provided non-root systemd unit or Docker NET_RAW-only option for live capture'
    else
        reason="$(printf '%s\n' "$other_errors" | sed -n '1s/^ERROR: //p')"
        [[ -n "$reason" ]] || reason='preflight failed; see the output above'
        verdict="DEMO NOT READY: $reason"
    fi
fi

printf '%s\n' "$verdict"
[[ "$verdict" == 'DEMO READY' ]] || exit 1