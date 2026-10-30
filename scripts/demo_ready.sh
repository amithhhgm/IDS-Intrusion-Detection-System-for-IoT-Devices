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
            CAPTURE_INTERFACE|MONITOR_IP|DEMO_HOSTS|CAPTURE_ALLOWLIST|\
            XAI_IDS_LIVE_CAPTURE_MODE|XAI_IDS_CAPTURE_INTERFACE|\
            XAI_IDS_CAPTURE_PROMISCUOUS|\
            XAI_IDS_MONITOR_IP|XAI_IDS_CAPTURE_ALLOWLIST|XAI_IDS_DEMO_HOSTS|\
            XAI_IDS_IOT_DEVICE_IPS|\
            XAI_IDS_DEMO_HOSTS_ONLY|XAI_IDS_DROP_PUBLIC|XAI_IDS_OOD_THRESHOLD|\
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
unset XAI_IDS_SKIP_CAPABILITY_CHECK

interface="${INTERFACE:-${CAPTURE_INTERFACE:-${XAI_IDS_CAPTURE_INTERFACE:-wlp8s0}}}"
monitor_ip="${MONITOR_IP:-${XAI_IDS_MONITOR_IP:-}}"
ipv4_line=""
if command -v ip >/dev/null 2>&1; then
    ipv4_line="$(ip -4 -o addr show dev "$interface" 2>/dev/null | awk 'NR == 1 {print $4}' || true)"
    if [[ -z "$monitor_ip" ]]; then
        monitor_ip="${ipv4_line%/*}"
    fi
fi
monitor_ip="${monitor_ip:-<unknown>}"
capture_allowlist="${CAPTURE_ALLOWLIST:-${XAI_IDS_CAPTURE_ALLOWLIST:-}}"
if [[ -n "${ipv4_line:-}" ]]; then
    detected_network="$("$ROOT_DIR/venv/bin/python" -c \
        'import ipaddress,sys; print(ipaddress.ip_interface(sys.argv[1]).network)' \
        "$ipv4_line")"
    if [[ -n "${XAI_IDS_MONITOR_IP:-}" && "$XAI_IDS_MONITOR_IP" != "${ipv4_line%/*}" ]]; then
        printf 'WARNING: XAI_IDS_MONITOR_IP=%s is stale; using detected %s for this run.\n' \
            "$XAI_IDS_MONITOR_IP" "${ipv4_line%/*}" >&2
        monitor_ip="${ipv4_line%/*}"
    fi
    if [[ -z "$capture_allowlist" ]]; then
        capture_allowlist="$detected_network"
    elif ! CAPTURE_ALLOWLIST="$capture_allowlist" IPV4_ADDRESS="${ipv4_line%/*}" python3 - <<'PY'
import ipaddress, os
networks = [ipaddress.ip_network(item.strip(), strict=False) for item in os.environ["CAPTURE_ALLOWLIST"].split(",") if item.strip()]
raise SystemExit(0 if any(ipaddress.ip_address(os.environ["IPV4_ADDRESS"]) in network for network in networks) else 1)
PY
    then
        printf 'WARNING: XAI_IDS_CAPTURE_ALLOWLIST=%s is stale; using detected %s for this run.\n' \
            "$capture_allowlist" "$detected_network" >&2
        capture_allowlist="$detected_network"
    fi
fi
demo_hosts="${DEMO_HOSTS:-${XAI_IDS_DEMO_HOSTS:-<none>}}"
iot_devices="${XAI_IDS_IOT_DEVICE_IPS:-}"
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
printf '  capture allowlist: %s\n' "${capture_allowlist:-<none>}"
printf '  demo hosts: %s\n' "$demo_hosts"
printf '  protected IoT IPs: %s\n' "${iot_devices:-<none>}"
if [[ -n "$iot_devices" ]]; then
    protected_targets="$iot_devices"
elif [[ "$demo_hosts" != "<none>" ]]; then
    protected_targets="$demo_hosts"
else
    protected_targets="$monitor_ip (current monitor interface)"
fi
printf '  effective protected target(s): %s\n' "$protected_targets"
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
stress_report="${XAI_IDS_BENIGN_STRESS_REPORT:-}"
max_age_hours="${XAI_IDS_BENIGN_STRESS_MAX_AGE_HOURS:-24}"
set +e
baseline_results="$("$ROOT_DIR/venv/bin/python" - "$baseline_report" "$stress_report" "$max_age_hours" <<'PY'
import glob
import json
import os
import sys
from datetime import datetime, timezone

production_path, stress_path, max_age_raw = sys.argv[1:]
try:
    max_age_hours = float(max_age_raw)
    if max_age_hours <= 0:
        raise ValueError
except ValueError:
    print("benign stress baseline: FAILED (max age must be a positive number of hours)")
    print("false")
    print("false")
    raise SystemExit(0)

def read_report(path):
    try:
        with open(path, encoding="utf-8") as report_file:
            report = json.load(report_file)
        return report if isinstance(report, dict) else None
    except (OSError, json.JSONDecodeError):
        return None

production_ok = False
if not production_path:
    print("production baseline: NOT PROVIDED (set XAI_IDS_BENIGN_CALIBRATION_REPORT)")
else:
    production = read_report(production_path)
    if production is None:
        print("production baseline: FAILED (report missing or invalid)")
    elif (
        production.get("baseline_mode") != "production"
        or production.get("effective_drop_public") is not True
        or production.get("effective_demo_hosts_only") is not True
    ):
        print("production baseline: FAILED (report was not captured with production filters enabled)")
    elif production.get("capture_error") is not None or production.get("packets_captured", 0) <= 0:
        print("production baseline: FAILED (capture error or no packets captured)")
    elif production.get("packet_accounting_matches") is not True:
        print("production baseline: FAILED (packet drop counters do not reconcile)")
    else:
        flows = production.get("flow_count", 0)
        if flows == 0:
            arp = production.get("arp_packets_seen", "not recorded")
            accepted_ip = production.get("ip_packets_passed_filters", "not recorded")
            print(
                f"production baseline: capture working; flows=0 "
                f"(ARP packets={arp}, IP packets passed filters={accepted_ip}; "
                "no complete IP flow was assembled)"
            )
        else:
            print(f"production baseline: capture working; flows={flows}")
        production_ok = True

if not stress_path:
    candidates = glob.glob(os.path.join("reports", "benign_stress_calibration_*.json"))
    def report_time(path):
        report = read_report(path)
        try:
            timestamp = datetime.fromisoformat(report["created_at"])
            return timestamp.replace(tzinfo=timezone.utc) if timestamp.tzinfo is None else timestamp
        except (TypeError, KeyError, ValueError):
            return datetime.min.replace(tzinfo=timezone.utc)
    stress_path = max(candidates, key=report_time) if candidates else ""

stress_ok = False
if not stress_path:
    print("stress baseline: NOT PROVIDED (run calibrate_benign.py --stress)")
else:
    stress = read_report(stress_path)
    if stress is None or stress.get("baseline_mode") != "stress":
        print("stress baseline: FAILED (report missing, invalid, or not a stress measurement)")
    else:
        try:
            generated = datetime.fromisoformat(stress["created_at"])
            generated = generated.replace(tzinfo=timezone.utc) if generated.tzinfo is None else generated
            age_hours = (datetime.now(timezone.utc) - generated).total_seconds() / 3600
            recent = 0 <= age_hours <= max_age_hours
        except (KeyError, TypeError, ValueError):
            recent = False
            age_hours = None
        flow_count = stress.get("flow_count", 0)
        minimum = stress.get("minimum_flows", 50)
        ml_alerts = stress.get("ml_attack_alert_count", stress.get("guarded_model_attack_alerts", -1))
        rule_alerts = stress.get("shown_rule_alert_count", stress.get("rule_alert_count", -1))
        if not recent:
            age_text = "unknown" if age_hours is None else f"{age_hours:.2f} hours"
            print(f"stress baseline: FAILED (stale or invalid timestamp; age={age_text})")
        elif flow_count < minimum:
            print(f"stress baseline: INCONCLUSIVE ({flow_count}/{minimum} minimum flows)")
        elif stress.get("capture_error") is not None:
            print("stress baseline: FAILED (capture error)")
        elif stress.get("packet_accounting_matches") is not True:
            print("stress baseline: FAILED (packet drop counters do not reconcile)")
        elif ml_alerts != 0 or rule_alerts != 0:
            print(f"stress baseline: FAILED (ML attack alerts={ml_alerts}, rule alerts={rule_alerts})")
        else:
            print(f"stress baseline: passed ({flow_count} flows; zero shown ML/rule alerts; age={age_hours:.2f} hours)")
            stress_ok = True

print(str(production_ok).lower())
print(str(stress_ok).lower())
PY
)"
baseline_status=$?
set -e
production_ready="$(printf '%s\n' "$baseline_results" | tail -n 2 | head -n 1)"
stress_ready="$(printf '%s\n' "$baseline_results" | tail -n 1)"
printf '%s\n' "$baseline_results" | sed '$d' | sed '$d' | sed 's/^/  /'
baseline_ready=false
if [[ "$baseline_status" -eq 0 && "$production_ready" == true && "$stress_ready" == true ]]; then
    baseline_ready=true
fi

set +e
preflight_output="$(bash "$ROOT_DIR/scripts/check_live_capture.sh" 2>&1)"
preflight_status=$?
set -e
printf '%s\n' "$preflight_output" \
    | sed -E '/^One-time fix:/d'

verdict=""
if [[ "$ui_ready" != true ]]; then
    verdict='DEMO NOT READY: sidebar defaults or withheld-flows counter are not confirmed'
elif [[ "$baseline_ready" != true ]]; then
    verdict='DEMO NOT READY: production or stress benign baseline is missing, failed, inconclusive, or stale'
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