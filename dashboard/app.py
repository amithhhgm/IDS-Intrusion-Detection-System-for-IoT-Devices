"""
XAI-IDS: Real-Time XAI Dashboard
Streamlit app — live alert stream, SHAP charts, LIME explanations, LLM summaries.
Two role-based views: Technical and Non-Technical.

Run: streamlit run dashboard/app.py
"""

import time
import json
import logging
import os
import ipaddress
import subprocess
from collections import OrderedDict, deque
from numbers import Real
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from pathlib import Path
from datetime import datetime
from typing import Optional

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="XAI-IDS Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ──────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
import sys; sys.path.insert(0, str(ROOT))

from config import (
    LIVE_CAPTURE_ALLOWLIST, LIVE_CAPTURE_BPF, LIVE_CAPTURE_BROADCAST_CIDRS,
    LIVE_CAPTURE_DENYLIST, LIVE_CAPTURE_DROP_PUBLIC,
    LIVE_CAPTURE_PROMISCUOUS, LIVE_CAPTURE_MODE,
    LIVE_CAPTURE_INTERFACE,
    LIVE_DEMO_HOSTS, LIVE_DEMO_HOSTS_ONLY, LIVE_CAPTURE_SOURCE_IP_WINDOWS,
    LIVE_OOD_THRESHOLD, LIVE_SOURCE_WINDOW_PACKETS, LIVE_SOURCE_WINDOW_SECONDS,
    LIVE_SCAN_DISTINCT_HOSTS, LIVE_SCAN_DISTINCT_PORTS, LIVE_SCAN_WINDOW_SECONDS,
    LIVE_BRUTE_FORCE_THRESHOLD, LIVE_BRUTE_FORCE_WINDOW_SECONDS,
    LIVE_FLOOD_THRESHOLD, LIVE_FLOOD_WINDOW_SECONDS,
    LIVE_FLOOD_SOURCE_THRESHOLD, LIVE_SLOWLORIS_THRESHOLD,
    LIVE_SLOWLORIS_WINDOW_SECONDS, LIVE_SLOWLORIS_MIN_OPEN_SECONDS,
    LIVE_ARP_SPOOF_THRESHOLD, LIVE_ARP_SPOOF_WINDOW_SECONDS,
    LIVE_VULNERABILITY_SCAN_THRESHOLD,
    LIVE_VULNERABILITY_SCAN_WINDOW_SECONDS, LIVE_OS_SCAN_THRESHOLD,
    LIVE_SOURCE_ALERT_RATE_LIMIT, LIVE_SOURCE_ALERT_WINDOW_SECONDS,
    LIVE_CAPTURE_STALL_SECONDS,
    LIVE_CAPTURE_MAX_RESTARTS,
    LIVE_ALERT_HOLD_SECONDS,
    LIVE_MODEL_PATH,
    LIVE_IOT_DEVICE_IPS, LIVE_MONITOR_IP,
    MODEL_DIR, RESULT_DIR, LABEL_MAP, N_CLASSES,
)
from data.schema import FEATURE_NAMES
from dashboard.traffic_safety import (
    effective_capture_allowlist, flow_filter_reason, flow_is_allowed,
    is_impossible_network_label, load_ood_guard, combine_host_networks,
    parse_demo_hosts, parse_iot_device_ips, parse_networks,
)
from dashboard.production import (
    append_withheld_audit,
    capture_status_path,
    configure_json_logging,
    export_alerts,
    make_alert_id,
    persist_alert,
    publish_capture_status,
    update_alert_correlation,
)
from dashboard.network_config import resolve_network
from dashboard.rule_alerts import (
    add_evidence_fields,
    group_alerts_for_display,
    non_technical_rule_summary,
    recommended_next_step,
    rule_target_details,
    rule_severity,
)
logger = logging.getLogger("dashboard")
LOW_CONFIDENCE_THRESHOLD = float(os.getenv("XAI_IDS_CONFIDENCE_THRESHOLD", "0.70"))
ACTIVE_LABEL_MAP = dict(LABEL_MAP)
WITHHELD_FLOWS_METRIC_LABEL = (
    "N flows withheld (out-of-distribution or low confidence)"
)
def should_hide_noisy_alert(alert: dict) -> bool:
    """Hide noisy model review/OOD findings while keeping rule alerts visible."""
    if alert.get("rule_alert"):
        return False
    if alert.get("label", 0) < 0:
        return True
    if (
        alert.get("needs_review")
        or alert.get("impossible_label")
        or alert.get("withheld_reason")
    ):
        return True
    return bool(alert.get("label", 0) > 0 and alert.get("confidence", 0.0) < LOW_CONFIDENCE_THRESHOLD)


def get_visible_alerts(alerts: list) -> list:
    """Return rule alerts and high-confidence attack predictions only."""
    return [
        alert for alert in alerts
        if alert.get("rule_alert")
        or alert.get("replay")
        or (
            alert.get("label", 0) > 0
            and not should_hide_noisy_alert(alert)
        )
    ]


def make_empty_alert_message(alerts: list) -> str:
    """Report how many flows were withheld from the live alert stream."""
    if not alerts:
        return "No alerts yet. Waiting for traffic..."
    hidden = [alert for alert in alerts if should_hide_noisy_alert(alert)]
    if hidden:
        return f"{len(hidden)} flows withheld (out-of-distribution or low confidence)."
    return "No alerts yet. Waiting for traffic..."


def on_demo_mode_change() -> None:
    if st.session_state["demo_mode"]:
        st.session_state["live_mode"] = False


def on_live_mode_change() -> None:
    if st.session_state["live_mode"]:
        st.session_state["demo_mode"] = False


def on_replay_mode_change() -> None:
    if st.session_state["replay_mode"]:
        st.session_state["demo_mode"] = False
        st.session_state["live_mode"] = False


def append_withheld_alert_log(alert: dict) -> None:
    """Persist withheld-flow metadata to a capped JSONL audit log without payloads."""
    if not alert:
        return
    append_withheld_audit(alert, ROOT / "logs" / "withheld_flows.jsonl")


def interface_ipv4_settings(interface: str) -> tuple[Optional[str], Optional[ipaddress.IPv4Network]]:
    """Resolve the current interface IPv4 address and subnet without static configuration."""
    try:
        result = subprocess.run(
            ["ip", "-4", "-o", "addr", "show", "dev", interface],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        logger.warning("could_not_resolve_capture_interface_address: %s", exc)
        return None, None
    if result.returncode != 0:
        return None, None
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) > 3:
            try:
                configured_interface = ipaddress.ip_interface(fields[3])
            except ValueError:
                continue
            if isinstance(configured_interface, ipaddress.IPv4Interface):
                return str(configured_interface.ip), configured_interface.network
    return None, None


def dedupe_ml_alert(
    alert: dict,
    recent: dict[tuple[str, int], float],
    *,
    now: Optional[float] = None,
) -> bool:
    """Suppress repeated model alerts per source IP and class for 30 seconds."""
    if (
        alert.get("rule_alert")
        or alert.get("replay")
        or alert.get("source_ip") is None
        or alert.get("label", 0) <= 0
    ):
        return False
    key = (alert.get("source_ip"), int(alert["label"]))
    now = time.time() if now is None else now
    for stale_key, stale_ts in list(recent.items()):
        if now - stale_ts > 30.0:
            del recent[stale_key]
    if key in recent:
        if now - recent[key] <= 30.0:
            return True
    if len(recent) >= 4096:
        if isinstance(recent, OrderedDict):
            recent.popitem(last=False)
        else:
            recent.pop(next(iter(recent)))
    recent[key] = now
    if isinstance(recent, OrderedDict):
        recent.move_to_end(key)
    return False


def rate_limit_ml_alert(
    alert: dict,
    recent: OrderedDict[str, deque[float]],
    *,
    now: Optional[float] = None,
    max_alerts: int = LIVE_SOURCE_ALERT_RATE_LIMIT,
    window_seconds: float = LIVE_SOURCE_ALERT_WINDOW_SECONDS,
    max_sources: int = 4096,
) -> bool:
    """Return True when a source exceeded its bounded sliding-window ML quota."""
    if alert.get("rule_alert") or alert.get("label", 0) <= 0:
        return False
    timestamp = time.time() if now is None else now
    source_ip = str(alert.get("source_ip") or "unknown")
    for source, events in list(recent.items()):
        while events and timestamp - events[0] >= window_seconds:
            events.popleft()
        if not events:
            recent.pop(source, None)
    events = recent.get(source_ip)
    if events is None:
        while len(recent) >= max_sources:
            recent.popitem(last=False)
        events = deque(maxlen=max_alerts)
        recent[source_ip] = events
    else:
        recent.move_to_end(source_ip)
    if len(events) >= max_alerts:
        return True
    events.append(timestamp)
    return False


def format_metric(value, spec=".4f", placeholder="N/A"):
    """Format numeric dashboard values without applying numeric specs to placeholders."""
    if isinstance(value, Real) and not isinstance(value, bool):
        return format(value, spec)
    return placeholder

# ── Colour palette ─────────────────────────────────────────────
NAVY   = "#0D2B55"
BLUE   = "#1A56A0"
TEAL   = "#0F7B6C"
RED    = "#C0392B"
ORANGE = "#BA7517"
WHITE  = "#FFFFFF"

SEVERITY_COLOUR = {
    "Critical": RED,
    "High":     ORANGE,
    "Medium":   "#F39C12",
    "Review":   "#7F77DD",
    "Low":      TEAL,
    "Normal":   TEAL,
    "Info":     BLUE,
}


# ── CSS ────────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
    <style>
    .metric-card {
        background: #F0F4FA; border-radius: 8px;
        padding: 14px 18px; margin-bottom: 8px;
        border-left: 4px solid #1A56A0;
    }
    .alert-critical { border-left: 4px solid #C0392B !important; background: #FEF0EE !important; }
    .alert-high     { border-left: 4px solid #BA7517 !important; background: #FFF8EC !important; }
    .alert-normal   { border-left: 4px solid #0F7B6C !important; background: #E1F5EE !important; }
    .alert-review   { border-left: 4px solid #7F77DD !important; background: #F3F0FF !important; }
    .llm-box {
        background: #EEF4FB; border-radius: 8px;
        padding: 14px; border: 1px solid #BDD5ED;
        font-size: 14px; line-height: 1.6;
    }
    .badge {
        display: inline-block; padding: 3px 10px;
        border-radius: 12px; font-size: 12px;
        font-weight: bold; color: white;
    }
    </style>
    """, unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────
def init_state():
    defaults = {
        "alerts":        [],
        "model_loaded":  False,
        "lgbm":          None,
        "shap_exp":      None,
        "lime_exp":      None,
        "llm_exp":       None,
        "onnx_engine":   None,
        "scaler":        None,
        "ood_guard":     None,
        "live_capture":  None,
        "live_capture_config": None,
        "capture_session_id": make_alert_id(),
        "global_shap":   None,
        "n_processed":   0,
        "n_detected":    0,
        "n_ood":         0,
        "n_withheld":    0,
        "recent_ml_alerts": {},
        "recent_source_alerts": OrderedDict(),
        "view":          "Technical",
        "alert_display_started": {},
        "alert_details_expanded": {},
        "pause_live_updates": False,
        "group_repeated_alerts": False,
        "replay_mode": False,
        "replay_class": "Benign_Final",
        "replay_iterator": None,
        "replay_iterator_class": None,
        "replay_sequence": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def retain_alerts(alerts: list[dict], max_alerts: int, hold_seconds: float,
                  now: Optional[float] = None) -> list[dict]:
    """Trim old alerts while retaining every alert still within its display hold."""
    current = time.monotonic() if now is None else now
    starts = st.session_state.setdefault("alert_display_started", {})
    unique: dict[str, dict] = {}
    for alert in alerts:
        alert_id = str(alert.get("alert_id") or id(alert))
        starts.setdefault(alert_id, current)
        unique[alert_id] = alert
    alerts = list(unique.values())
    held = [
        alert for alert in alerts
        if current - starts.get(str(alert.get("alert_id") or id(alert)), current) < hold_seconds
    ]
    unheld = [
        alert for alert in alerts
        if current - starts.get(str(alert.get("alert_id") or id(alert)), current) >= hold_seconds
    ]
    retained = held + unheld[-max_alerts:]
    return retained


def details_expanded(alert_id: str) -> bool:
    """Return the persisted Details state for one alert card."""
    return bool(
        st.session_state.setdefault("alert_details_expanded", {}).get(
            str(alert_id), False
        )
    )


def should_poll_live_updates(paused: bool) -> bool:
    """Capture remains active while paused; only UI queue polling is frozen."""
    return not paused


def ensure_models_loaded():
    """Load models on demand, after live capture has had a chance to start."""
    if not st.session_state["model_loaded"]:
        with st.spinner("Loading models..."):
            lgbm, shap_exp, onnx_engine, llm_exp, scaler, ood_guard = load_models()
            st.session_state.update({
                "lgbm": lgbm,
                "shap_exp": shap_exp,
                "onnx_engine": onnx_engine,
                "llm_exp": llm_exp,
                "scaler": scaler,
                "ood_guard": ood_guard,
                "model_loaded": True,
            })
        st.success("Models loaded ✓")
    return (
        st.session_state["lgbm"],
        st.session_state["shap_exp"],
        st.session_state["llm_exp"],
    )


@st.cache_resource
def load_models():
    """Load all models once and cache."""
    from dashboard.artifact_integrity import verify_artifacts
    from models.lightgbm_model import LightGBMDetector
    from models.onnx_export import ONNXInferenceEngine
    from data.preprocessing import load_scaler
    from xai.shap_explainer import TreeSHAPExplainer
    from xai.llm_explainer import LLMExplainer

    lgbm = LightGBMDetector()
    model_path = Path(LIVE_MODEL_PATH) if LIVE_MODEL_PATH else None
    live_artifact_dir = None
    if model_path:
        if not model_path.is_absolute():
            model_path = ROOT / model_path
        live_artifact_dir = model_path.parent
    else:
        verify_artifacts()
    try:
        lgbm.load(model_path)
        loaded = True
    except Exception:
        logger.exception("lightgbm_load_failed")
        loaded = False

    shap_exp = TreeSHAPExplainer(lgbm) if loaded else None

    try:
        onnx_engine = ONNXInferenceEngine()
    except Exception:
        onnx_engine = None

    llm_exp = LLMExplainer()
    try:
        scaler = load_scaler(
            live_artifact_dir / "live_scaler.pkl"
            if live_artifact_dir else None
        )
    except Exception as exc:
        logger.warning("Scaler load failed: %s", exc)
        scaler = None

    try:
        ood_guard = load_ood_guard(
            live_artifact_dir / "live_ood_reference.pkl"
            if live_artifact_dir else None
        )
    except Exception as exc:
        logger.warning("Live OOD reference load failed: %s", exc)
        ood_guard = None

    if live_artifact_dir:
        mapping_path = live_artifact_dir / "live_label_mapping.json"
        if mapping_path.exists():
            try:
                ACTIVE_LABEL_MAP.clear()
                ACTIVE_LABEL_MAP.update({
                    int(key): value
                    for key, value in json.loads(mapping_path.read_text()).items()
                })
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                logger.exception("live_label_mapping_load_failed")
    return lgbm if loaded else None, shap_exp, onnx_engine, llm_exp, scaler, ood_guard


def get_severity(label: int, confidence: float) -> str:
    if label < 0:
        return "Info"
    if label == 0:
        return "Normal"
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        return "Review"
    if confidence >= 0.95:
        return "Critical"
    if confidence >= 0.80:
        return "High"
    if confidence >= 0.60:
        return "Medium"
    return "Low"


def is_low_confidence_alert(alert: dict) -> bool:
    """Derive review state from the prediction, never from stale display metadata."""
    return bool(alert.get("needs_review")) or (
        alert.get("label", 0) > 0
        and alert.get("confidence", 0.0) < LOW_CONFIDENCE_THRESHOLD
    )


def generate_demo_alert() -> dict:
    """Generate a synthetic demo alert when no live stream is available."""
    import random
    attack_labels = [1, 2, 8, 11, 15, 20, 24, 0, 0, 0]  # weighted toward normal
    label = random.choice(attack_labels)
    confidence = random.uniform(0.75, 0.99) if label > 0 else random.uniform(0.88, 0.99)
    x_demo = np.random.rand(78).astype(np.float32)
    # Simulate realistic values
    x_demo[0]  = np.random.exponential(0.3)   # flow_duration
    x_demo[14] = np.random.exponential(0.5)   # flow_packets_per_sec
    x_demo[21] = np.random.uniform(0, 1)      # syn_flag_count (high for DDoS)

    return {
        "timestamp":   datetime.now().strftime("%H:%M:%S.%f")[:12],
        "source_ip":   f"192.168.{random.randint(1,10)}.{random.randint(2,254)}",
        "dest_ip":     f"10.0.0.{random.randint(1,50)}",
        "label":       label,
        "class_name":  ACTIVE_LABEL_MAP.get(label, "Unknown"),
        "confidence":  round(confidence, 4),
        "severity":    get_severity(label, confidence),
        "features":    x_demo,
        "shap_result": None,
        "lime_result": None,
        "llm_summary": None,
    }


def make_review_summary(summary: str) -> str:
    """Replace firm blocking advice when the prediction is below the review threshold."""
    recommendation = "Recommended action:"
    explanation = summary.split(recommendation, 1)[0].rstrip(" .")
    return (
        f"Low confidence ({LOW_CONFIDENCE_THRESHOLD:.0%} threshold): needs review before "
        f"action. {explanation}. Recommended action: review the traffic and corroborate "
        "with additional signals; do not block based on this alert alone."
    )


def make_rule_alert(rule: dict) -> dict:
    """Adapt a packet heuristic event to the dashboard alert contract."""
    explanation = rule["explanation"]
    timestamp = float(rule["timestamp"])
    first_seen = float(rule.get("first_seen", timestamp))
    last_seen = float(rule.get("last_seen", timestamp))
    is_port_scan = "port scan" in str(rule["alert_type"]).lower()
    is_brute_force = "repeated connection" in str(rule["alert_type"]).lower()
    rule_text = str(rule["alert_type"]).lower()
    is_arp_spoof = "arp spoof" in rule_text or "arpspoof" in rule_text
    is_flood = any(
        marker in rule_text
        for marker in (
            "flood", "slowloris", "fragmentation", "pshack", "rstfin",
        )
    )
    count = int(rule.get("observed_count", rule.get("distinct_count", 0)))
    threshold = int(rule.get(
        "threshold",
        LIVE_BRUTE_FORCE_THRESHOLD if is_brute_force
        else LIVE_ARP_SPOOF_THRESHOLD if is_arp_spoof
        else LIVE_FLOOD_THRESHOLD if is_flood
        else LIVE_SCAN_DISTINCT_PORTS if is_port_scan
        else LIVE_SCAN_DISTINCT_HOSTS,
    ))
    alert = {
        "alert_id": rule.get("alert_id") or make_alert_id(),
        "alert_update": bool(rule.get("alert_update")),
        "timestamp": datetime.fromtimestamp(timestamp).strftime("%H:%M:%S.%f")[:12],
        "timestamp_epoch": timestamp,
        "first_seen": datetime.fromtimestamp(first_seen).strftime("%H:%M:%S.%f")[:12],
        "last_seen": datetime.fromtimestamp(last_seen).strftime("%H:%M:%S.%f")[:12],
        "source_ip": rule["source_ip"],
        "source_mac": rule.get("source_mac"),
        "dest_ip": rule["dest_ip"],
        "destination_port": rule.get("destination_port", rule.get("dest_port")),
        "dest_port": rule.get("dest_port", rule.get("destination_port")),
        "session_id": rule.get("session_id"),
        "capture_started_at": rule.get("capture_started_at"),
        "first_packet_captured_at": rule.get("first_packet_captured_at"),
        "first_rule_threshold_at": rule.get("first_rule_threshold_at"),
        "rule_threshold_crossed_at": rule.get("rule_threshold_crossed_at"),
        "rule_alert_queued_at": rule.get("rule_alert_queued_at"),
        "label": -2,
        "class_name": rule["alert_type"],
        "confidence": None,
        "severity": "Review",
        "traffic_label": "Live",
        "alert_source": "Rule",
        "rule_alert": True,
        "observed_count": count,
        "distinct_count": count,
        "threshold": threshold,
        "window_seconds": float(rule.get(
            "window_seconds",
            LIVE_BRUTE_FORCE_WINDOW_SECONDS if is_brute_force
            else LIVE_ARP_SPOOF_WINDOW_SECONDS if is_arp_spoof
            else LIVE_FLOOD_WINDOW_SECONDS if is_flood
            else LIVE_SCAN_WINDOW_SECONDS,
        )),
        "rate_per_second": float(
            rule.get(
                "rate_per_second",
                count / float(rule.get("window_seconds", LIVE_SCAN_WINDOW_SECONDS)),
            )
        ),
        "target_ips": rule.get("target_ips", []),
        "targets_truncated": rule.get("targets_truncated", False),
        "protected_target_ip": rule.get("protected_target_ip"),
        "scanned_range": rule.get("scanned_range"),
        "port_sample": rule.get("port_sample", []),
        "protocol_mix": rule.get("protocol_mix", "Unknown"),
        "arp_claimed_ip": rule.get("arp_claimed_ip"),
        "arp_claimed_mac": rule.get("arp_claimed_mac"),
        "arp_recipient_ip": rule.get("arp_recipient_ip"),
        "conflicting_replies": rule.get("conflicting_replies", 0),
        "unsolicited_replies": rule.get("unsolicited_replies", 0),
        "corroborated_count": rule.get("corroborated_count", 0),
        "correlation_id": rule.get("correlation_id"),
        "correlated_alert_ids": rule.get("correlated_alert_ids", []),
        "explanation": explanation,
        "repeat_count": 1,
        "cooldown_seconds": (
            LIVE_BRUTE_FORCE_WINDOW_SECONDS
            if is_brute_force else LIVE_FLOOD_WINDOW_SECONDS
            if is_flood else LIVE_ARP_SPOOF_WINDOW_SECONDS
            if is_arp_spoof else LIVE_SCAN_WINDOW_SECONDS
        ),
        "mitre_attack": (
            "T1110 Brute Force"
            if is_brute_force
        else "T1557 Adversary-in-the-Middle"
        if is_arp_spoof
        else "T1498 Network Denial of Service"
        if is_flood
        else "T1046 Network Service Discovery"
        if is_port_scan or any(
            marker in rule_text
            for marker in ("osscan", "vulnerability", "pingsweep")
        )
        else "T1018 Remote System Discovery"
        ),
        "recommended_next_step": recommended_next_step(rule),
        "needs_review": True,
        "needs_review_reason": (
            "A rule-based scan heuristic threshold was reached. Verify the traffic; "
            "this is not a trained detector and does not recommend blocking."
        ),
        "features": None,
        "shap_result": None,
        "lime_result": None,
        "llm_summary": explanation,
    }
    add_evidence_fields(alert)
    alert["severity"] = rule_severity(alert["evidence_band"])
    return alert


def _protected_target_for_alert(alert: dict, protected_hosts: tuple) -> Optional[str]:
    endpoints = (alert.get("source_ip"), alert.get("dest_ip"))
    for endpoint in endpoints:
        if endpoint:
            try:
                address = ipaddress.ip_address(str(endpoint))
            except ValueError:
                continue
            for network in protected_hosts:
                if address.version == network.version and address in network:
                    return str(address)
    if protected_hosts:
        return str(protected_hosts[0].network_address)
    return None


def _add_protected_target_explanation(alert: dict, protected_hosts: tuple) -> None:
    target = alert.get("protected_target_ip") or _protected_target_for_alert(
        alert, protected_hosts
    )
    if not target:
        return
    alert["protected_target_ip"] = target
    if alert.get("rule_alert"):
        return
    explanation = alert.get("llm_summary") or ""
    if f"target: {target}" not in explanation:
        alert["llm_summary"] = f"{explanation.rstrip()} target: {target}".strip()


# ── Sidebar ─────────────────────────────────────────────────────
def render_sidebar():
    from dashboard.live_capture import detect_interface

    with st.sidebar:
        pause_live_updates = st.checkbox(
            "Pause live updates",
            value=st.session_state.get("pause_live_updates", False),
            key="pause_live_updates",
            help="Freeze the alert list while capture continues in the background.",
        )
        group_repeated_alerts = st.checkbox(
            "Group repeated alerts",
            value=st.session_state.get("group_repeated_alerts", False),
            key="group_repeated_alerts",
            help="Combine near-duplicate rule alerts into one sequence card.",
        )
        alert_hold_seconds = st.number_input(
            "Alert display hold (seconds)",
            min_value=0.0,
            max_value=3600.0,
            value=max(float(LIVE_ALERT_HOLD_SECONDS), 0.0),
            step=5.0,
            help="Keep each alert card visible for at least this long unless cleared.",
        )
        if st.button("Clear alerts"):
            st.session_state["alerts"].clear()
            st.session_state["alert_display_started"].clear()
            st.session_state["alert_details_expanded"].clear()
        if st.session_state.get("demo_mode") and st.session_state.get("live_mode"):
            st.session_state["demo_mode"] = False

        demo_mode = st.checkbox(
            "Demo mode",
            value=st.session_state.get("demo_mode", False),
            key="demo_mode",
            on_change=on_demo_mode_change,
        )
        live_mode = st.checkbox(
            "Live capture mode",
            value=st.session_state.get("live_mode", False),
            key="live_mode",
            on_change=on_live_mode_change,
        )
        replay_mode = st.checkbox(
            "Replay CICIoT2023 test rows",
            value=st.session_state.get("replay_mode", False),
            key="replay_mode",
            on_change=on_replay_mode_change,
        )
        replay_class = st.session_state.get("replay_class", "Benign_Final")
        if replay_mode:
            from dashboard.replay import REPLAY_FOLDERS

            replay_class = st.selectbox(
                "Replay class",
                options=list(REPLAY_FOLDERS),
                index=list(REPLAY_FOLDERS).index(replay_class)
                if replay_class in REPLAY_FOLDERS else 0,
                key="replay_class",
            )
        interface = LIVE_CAPTURE_INTERFACE or detect_interface()
        interface_ip, _ = interface_ipv4_settings(interface)
        flow_timeout = 60.0
        bpf_filter = LIVE_CAPTURE_BPF
        drop_public = LIVE_CAPTURE_DROP_PUBLIC
        demo_hosts_only = False
        demo_hosts = (
            LIVE_IOT_DEVICE_IPS.strip()
            or LIVE_DEMO_HOSTS
            or LIVE_MONITOR_IP
            or interface_ip
            or ""
        )
        ood_threshold = LIVE_OOD_THRESHOLD
        source_ip_windows = LIVE_CAPTURE_SOURCE_IP_WINDOWS
        source_window_packets = LIVE_SOURCE_WINDOW_PACKETS
        source_window_seconds = LIVE_SOURCE_WINDOW_SECONDS
        attacker_ips_text = os.getenv(
            "ATTACKER_IPS", os.getenv("XAI_IDS_ATTACKER_IPS", "")
        )
        auto_detect_hosts = False
        detected_hosts = ()
        if live_mode:
            interface = st.text_input("Capture interface", value=interface)
            network = resolve_network(
                interface,
                LIVE_MONITOR_IP,
                LIVE_CAPTURE_ALLOWLIST,
                demo_hosts,
                attacker_ips_text,
            )
            for warning in network.warnings:
                st.warning(warning)
            auto_detect_hosts = st.checkbox("Auto-detect hosts", value=False)
            if auto_detect_hosts:
                detected_hosts = st.multiselect(
                    "Hosts from neighbor table",
                    options=list(network.neighbors),
                    default=[],
                    help="Select discovered neighbors to add to Demo host IPs and attacker IPs.",
                )
                if detected_hosts:
                    demo_hosts = ",".join(
                        dict.fromkeys(
                            [item.strip() for item in demo_hosts.split(",") if item.strip()]
                            + list(detected_hosts)
                        )
                    )
                    attacker_ips_text = ",".join(
                        dict.fromkeys(
                            [item.strip() for item in attacker_ips_text.split(",") if item.strip()]
                            + list(detected_hosts)
                        )
                    )
            flow_timeout = st.number_input(
                "Flow timeout (seconds)", min_value=5.0, max_value=3600.0,
                value=60.0, step=5.0,
            )
            bpf_filter = st.text_input("BPF filter", value=LIVE_CAPTURE_BPF)
            drop_public = st.checkbox(
                "Drop public endpoints", value=LIVE_CAPTURE_DROP_PUBLIC
            )
            demo_hosts_only = st.checkbox("Demo hosts only", value=LIVE_DEMO_HOSTS_ONLY)
            demo_hosts = st.text_input(
                "Demo host IPs", value=demo_hosts,
            )
            attacker_ips_text = st.text_input(
                "Attacker IPs", value=attacker_ips_text,
            )
            ood_threshold = st.slider(
                "OOD threshold (fraction)", min_value=0.0, max_value=1.0,
                value=min(max(LIVE_OOD_THRESHOLD, 0.0), 1.0), step=0.01,
            )
            source_ip_windows = st.checkbox(
                "Aggregate by source IP window",
                value=LIVE_CAPTURE_SOURCE_IP_WINDOWS,
            )
            if source_ip_windows:
                source_window_packets = st.number_input(
                    "Packets per source window", min_value=1, max_value=1000,
                    value=min(max(LIVE_SOURCE_WINDOW_PACKETS, 1), 1000), step=1,
                )
                source_window_seconds = st.number_input(
                    "Source window limit (seconds)", min_value=0.1, max_value=60.0,
                    value=min(max(LIVE_SOURCE_WINDOW_SECONDS, 0.1), 60.0), step=0.1,
                )
            if demo_hosts_only and not demo_hosts.strip():
                st.warning("Configure demo host IPs; no live flows will be kept.")
            elif demo_hosts.strip():
                try:
                    parse_demo_hosts(demo_hosts)
                except ValueError:
                    st.warning("Demo hosts must be individual IP addresses, not CIDRs or subnets.")
            st.caption("Live mode uses real packets only; replay/demo modes are disabled while enabled.")

        if replay_mode:
            st.caption("Replay streams held-out CICIoT2023 rows with model predictions and SHAP explanations.")
        if live_mode and st.session_state.get("live_capture") is not None:
            capture = st.session_state["live_capture"]
            with st.expander("Capture diagnostics", expanded=False):
                st.json({
                    "capture_status": (
                        "stalled"
                        if capture.stalled
                        else "running" if capture.running else "stopped"
                    ),
                    "last_packet_time": capture.last_packet_time,
                    "seconds_since_last_packet": capture.seconds_since_last_packet(),
                    "restart_count": capture.restart_count,
                    "stall_restart_count": capture.stall_restart_count,
                    "stall_timeout_seconds": capture.stall_timeout_seconds,
                    "arp_detection_enabled": capture.arp_enabled,
                    "effective_network": getattr(capture, "network_resolution", None),
                    **capture.metrics,
                    "target_visibility": capture.target_visibility(),
                    "arp_requests_by_source": dict(capture.arp_requests_by_source),
                    "arp_requests_from_configured_attackers": {
                        source: count
                        for source, count in capture.arp_requests_by_source.items()
                        if source in capture.attacker_ips
                    },
                    "session_id": capture.session_id,
                    "capture_started_at": capture._format_timestamp(capture.started_at),
                    "first_packet_captured_at": capture._format_timestamp(
                        capture.first_packet_at
                    ),
                    "first_rule_threshold_at": capture._format_timestamp(
                        capture.first_rule_threshold_at
                    ),
                    "last_rule_alert_queued_at": capture._format_timestamp(
                        capture.last_rule_alert_queued_at
                    ),
                })

        return (
            demo_mode, live_mode, interface, flow_timeout,
            bpf_filter, drop_public, demo_hosts_only, demo_hosts, ood_threshold,
            source_ip_windows, source_window_packets, source_window_seconds,
            attacker_ips_text, auto_detect_hosts, detected_hosts,
            pause_live_updates, alert_hold_seconds,
            group_repeated_alerts,
            replay_mode, replay_class,
        )


# ── Main content ─────────────────────────────────────────────────
def render_header():
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.markdown(f"""
        <h1 style='color:{NAVY}; margin-bottom:0'>
            🛡️ XAI-IDS — IoT Intrusion Detection
        </h1>
        <p style='color:#666; margin-top:4px'>
            K S Institute of Technology | Real-Time Dashboard
        </p>
        """, unsafe_allow_html=True)
    with col2:
        n = st.session_state["n_processed"]
        detected = st.session_state["n_detected"]
        rate = (detected / max(n, 1)) * 100
        st.metric("Detection Rate", f"{rate:.1f}%", delta=None)
    with col3:
        st.metric("Alerts Today", st.session_state["n_detected"])


def render_alert_exports() -> None:
    database = ROOT / "logs" / "alerts.sqlite"
    with st.container(horizontal=True):
        st.download_button(
            "Export alerts as JSON",
            data=export_alerts(database, "json"),
            file_name="xai_ids_alerts.json",
            mime="application/json",
        )
        st.download_button(
            "Export alerts as CSV",
            data=export_alerts(database, "csv"),
            file_name="xai_ids_alerts.csv",
            mime="text/csv",
        )


def _rule_title(alert: dict) -> str:
    alert_type = str(alert.get("class_name", "Rule alert"))
    if "ARP sweep" in alert_type:
        return "host discovery (ARP sweep)"
    if "host discovery" in alert_type.lower():
        return "host discovery"
    if "port scan" in alert_type.lower():
        return "port scan"
    if "repeated connection" in alert_type.lower():
        return "repeated connection attempts"
    return alert_type


def _render_rule_evidence(alert: dict, key: str) -> None:
    count = int(alert.get("observed_count") or alert.get("distinct_count") or 0)
    threshold = int(alert.get("threshold") or 1)
    window = float(alert.get("window_seconds") or LIVE_SCAN_WINDOW_SECONDS)
    ratio = float(alert.get("evidence_strength_ratio") or count / threshold)
    rate = float(alert.get("rate_per_second") or count / window)
    with st.container(horizontal=True):
        st.metric("Observed / threshold", f"{count} / {threshold}", f"{ratio:.1f}x")
        st.metric("Window", f"{window:g} s")
        st.metric("Rate", f"{rate:.1f} per second")
    st.caption("Evidence strength is rule-based evidence, not an ML confidence.")
    figure = go.Figure(
        go.Bar(
            x=[count, threshold],
            y=["Observed", "Threshold"],
            orientation="h",
            marker_color=[RED, TEAL],
            text=[str(count), str(threshold)],
            textposition="auto",
        )
    )
    figure.update_layout(
        title="Observed evidence vs rule threshold",
        height=145,
        margin=dict(l=0, r=0, t=35, b=0),
        paper_bgcolor="white",
        xaxis_title="Count",
    )
    st.plotly_chart(figure, width="stretch", key=f"rule-evidence-{key}")
    st.write(f"**Protocol mix:** {alert.get('protocol_mix') or 'Unknown'}")
    st.write(
        f"**First packet:** {alert.get('first_seen') or alert.get('timestamp', 'Unknown')}  "
        f"**Last packet:** {alert.get('last_seen') or alert.get('timestamp', 'Unknown')}"
    )
    for detail in rule_target_details(alert):
        st.write(detail)
    st.write(f"**MITRE ATT&CK:** {alert.get('mitre_attack', 'Not mapped')}")
    st.write(
        f"**Recommended next step:** "
        f"{alert.get('recommended_next_step', 'Review the source device; no automatic blocking.')}"
    )
    if alert.get("target_ips"):
        targets = ", ".join(alert["target_ips"])
        suffix = " (list capped at 20)" if alert.get("targets_truncated") else ""
        with st.expander("Show counted targets"):
            st.caption(f"{targets}{suffix}")


def _severity_badge(severity: str) -> str:
    color = SEVERITY_COLOUR.get(severity, BLUE)
    return (
        f"<span style='display:inline-block;padding:3px 10px;border-radius:999px;"
        f"background:{color};color:white;font-size:0.78rem;font-weight:700'>"
        f"{severity}</span>"
    )


def _rule_summary(alert: dict) -> str:
    title = _rule_title(alert)
    source = alert.get("source_ip", "unknown source")
    destination = alert.get("dest_ip", "unknown target")
    if "Recon-PingSweep" in str(alert.get("class_name", "")):
        target_ips = alert.get("target_ips") or []
        if target_ips:
            destination = ", ".join(target_ips)
    if "repeated connection" in str(alert.get("class_name", "")).lower():
        port = alert.get("destination_port", alert.get("dest_port", "?"))
        destination = f"{destination}:{port}"
    count = int(alert.get("observed_count") or alert.get("distinct_count") or 0)
    threshold = int(alert.get("threshold") or 0)
    return (
        f"{title} · {source} → {destination} · "
        f"{alert.get('timestamp', 'Unknown')} · {count}/{threshold}"
    )


def _render_rule_group(group: dict, index: int, view: str) -> None:
    members = group["alerts"]
    latest = members[-1]
    severity = latest.get("severity", "Review")
    color = SEVERITY_COLOUR.get(severity, BLUE)
    if group["kind"] == "incident":
        sequence = " then ".join(_rule_title(member) for member in members)
        heading = f"Reconnaissance sequence from {latest['source_ip']}: {sequence}"
    else:
        destination = latest.get("dest_ip", "unknown target")
        if "Recon-PingSweep" in str(latest.get("class_name", "")):
            target_ips = latest.get("target_ips") or []
            if target_ips:
                destination = ", ".join(target_ips)
        if "repeated connection" in str(latest.get("class_name", "")).lower():
            heading = (
                f"repeated connection attempts — {latest['source_ip']} → "
                f"{latest['dest_ip']}:{latest.get('destination_port', latest.get('dest_port', '?'))}"
            )
        else:
            heading = (
                f"{_rule_title(latest)} — {latest['source_ip']} → {destination}"
            )
    with st.container(border=True):
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;gap:1rem;"
            f"align-items:center'><strong>{heading}</strong>"
            f"{_severity_badge(severity)}</div>",
            unsafe_allow_html=True,
        )
        st.caption(_rule_summary(latest))
        st.caption(
            f"Evidence strength: {latest.get('evidence_band', 'Unknown')} "
            f"({latest.get('evidence_strength_ratio', 0.0):.1f}x threshold)"
        )
        first_seen = members[0].get("first_seen") or members[0].get("timestamp")
        last_seen = latest.get("last_seen") or latest.get("timestamp")
        st.caption(
            f"First seen: {first_seen} · Last seen: {last_seen} · "
            f"Repeat count: {len(members)}"
        )
        if group["kind"] == "incident":
            for member in members:
                st.write(
                    f"- {member.get('timestamp', 'Unknown')}: "
                    f"{_rule_title(member)} — {member.get('observed_count', 0)} "
                    f"observations ({member.get('evidence_band', 'Unknown')})"
                )
        if view == "Non-Technical":
            st.write(non_technical_rule_summary(latest))
            st.caption(f"MITRE ATT&CK: {latest.get('mitre_attack', 'Not mapped')}")
            st.caption(
                latest.get(
                    "recommended_next_step",
                    "Review whether the device is authorized; no automatic blocking.",
                )
            )
        with st.expander(
            "Details",
            expanded=details_expanded(str(latest.get("alert_id", index))),
        ):
            if group["kind"] == "incident":
                for member_index, member in enumerate(members):
                    st.markdown(
                        f"**{member.get('timestamp', 'Unknown')} — "
                        f"{_rule_title(member)}**"
                    )
                    _render_rule_evidence(member, f"{index}-{member_index}")
            else:
                _render_rule_evidence(latest, f"{index}")


def _render_ml_alert(alert: dict, index: int, view: str) -> None:
    label = alert["label"]
    severity = (
        alert["severity"]
        if alert.get("needs_review") or label < 0
        else get_severity(label, alert.get("confidence", 0.0))
    )
    confidence = alert.get("confidence")
    confidence_display = f"{confidence:.1%}" if confidence is not None else "N/A"
    name = alert["class_name"]
    if view == "Non-Technical":
        if label == 0 and not alert.get("replay"):
            return
        with st.container(border=True):
            st.markdown(
                f"**{alert.get('timestamp', '')} · {severity} · {name}**"
            )
            if alert.get("replay"):
                st.caption(
                    f"Replay ground truth: {alert.get('ground_truth_class', 'Unknown')} "
                    f"(model prediction is independent)"
                )
            st.write(alert.get("llm_summary") or "Generating explanation...")
        return

    with st.container(border=True):
        st.markdown(
            f"**{alert.get('timestamp', '')} · {name} · "
            f"{alert['source_ip']} → {alert['dest_ip']} · "
            f"Confidence: {confidence_display}**"
        )
        with st.expander(
            "Details",
            expanded=details_expanded(str(alert.get("alert_id", index))),
        ):
            st.write(f"**Severity:** {severity}")
            if alert.get("replay"):
                st.write(
                    f"**Replay ground truth:** `{alert.get('ground_truth_class', 'Unknown')}` "
                    f"(label {alert.get('ground_truth_label', 'Unknown')})"
                )
            st.write(f"**Source IP:** `{alert['source_ip']}`")
            if alert.get("ood_score") is not None:
                st.write(f"**OOD score:** {alert['ood_score']:.1%}")
                if alert.get("ood_features"):
                    st.caption(
                        "Outside training p01-p99: "
                        + ", ".join(alert["ood_features"])
                    )
            if alert.get("shap_result") and alert["shap_result"].get("top_features"):
                top = alert["shap_result"]["top_features"][:5]
                figure = go.Figure(go.Bar(
                    x=[feature["shap_value"] for feature in top],
                    y=[feature["name"] for feature in top],
                    orientation="h",
                    marker_color=[
                        RED if feature["shap_value"] > 0 else TEAL
                        for feature in top
                    ],
                ))
                figure.update_layout(
                    title="SHAP Local Attribution",
                    height=200,
                    margin=dict(l=0, r=0, t=30, b=0),
                    paper_bgcolor="white",
                )
                st.plotly_chart(
                    figure,
                    width="stretch",
                    key=f"alert-shap-{index}-{alert['timestamp']}",
                )
            if alert.get("raw_features") is not None:
                st.dataframe(
                    pd.DataFrame({
                        "Feature": FEATURE_NAMES,
                        "Raw value": alert["raw_features"],
                    }),
                    hide_index=True,
                    height=280,
                )
            if alert.get("llm_summary"):
                st.write(alert["llm_summary"])


def render_alert_stream(alerts: list, view: str, group_repeated_alerts: bool = False):
    st.markdown("### 🔴 Live Alert Stream")
    visible_alerts = get_visible_alerts(alerts)
    if not alerts:
        st.info("No alerts yet. Waiting for traffic...")
        return
    if not visible_alerts:
        st.info(make_empty_alert_message(alerts))
        return

    display_groups = group_alerts_for_display(
        visible_alerts, group_repeats=group_repeated_alerts
    )[-20:]
    for index, group in enumerate(reversed(display_groups)):
        if group["alerts"][0].get("rule_alert"):
            _render_rule_group(group, index, view)
        else:
            _render_ml_alert(group["alerts"][0], index, view)


def render_global_shap():
    """Global SHAP feature importance bar chart."""
    st.markdown("### 📊 Global Feature Importance (TreeSHAP)")

    shap_csv = MODEL_DIR / "global_shap_importance.csv"
    if shap_csv.exists():
        df = pd.read_csv(shap_csv).head(15)
        fig = px.bar(
            df, x="importance_mean", y="feature",
            orientation="h",
            color="importance_mean",
            color_continuous_scale=["#E6F1FB", NAVY],
            error_x="importance_std",
            labels={"importance_mean": "Mean |SHAP|", "feature": "Feature"},
            title="Top-15 Features by Global SHAP Importance",
        )
        fig.update_layout(
            height=480, showlegend=False,
            coloraxis_showscale=False,
            paper_bgcolor="white",
        )
        st.plotly_chart(fig, width="stretch", key="global-shap")
    else:
        st.info("Run `python train.py` first to generate SHAP importance.")


def render_metrics_panel():
    """Key performance metrics cards."""
    st.markdown("### 📈 System Metrics")

    result_file = RESULT_DIR / "training_results.json"
    if result_file.exists():
        with open(result_file) as f:
            res = json.load(f)

        edge_file = RESULT_DIR / "onnx_edge_report.json"
        edge_res = json.loads(edge_file.read_text()) if edge_file.exists() else {}
        federated_file = RESULT_DIR / "federated_ton_iot_results.json"
        federated_res = (
            json.loads(federated_file.read_text())
            if federated_file.exists() else {}
        )

        cols = st.columns(5)
        metrics = res.get("metrics", {})
        benchmark = edge_res.get("benchmark_cpu", {})
        federated_runs = federated_res.get("results", {})
        fedavg = federated_runs.get("fedavg", [])
        final_fedavg = fedavg[-1] if fedavg else {}

        with cols[0]:
            st.metric("Macro F1", format_metric(metrics.get("macro_f1")))
        with cols[1]:
            latency = format_metric(benchmark.get("mean_ms"), ".3f")
            st.metric("Inference Latency",
                      f"{latency} ms" if latency != "N/A" else latency,
                      delta="Edge target: <2ms")
        with cols[2]:
            size = format_metric(edge_res.get("int8_size_mb"), ".3f")
            st.metric("Model Size",
                      f"{size} MB" if size != "N/A" else size,
                      delta="INT8 ONNX")
        with cols[3]:
            fed_f1 = format_metric(final_fedavg.get("macro_f1"))
            st.metric("Federated Macro F1", fed_f1)
        with cols[4]:
            st.metric("XAI Faithfulness ΔAcc", "N/A")
    else:
        st.info("No training results found. Run `python train.py` first.")


def render_attack_distribution(alerts: list):
    """Pie chart of detected attack types."""
    if not alerts:
        return
    attack_alerts = [
        a for a in alerts if a["label"] > 0 and not a.get("needs_review")
    ]
    if not attack_alerts:
        return

    counts = {}
    for a in attack_alerts:
        name = a["class_name"]
        family = name.split("-")[0] if "-" in name else name
        counts[family] = counts.get(family, 0) + 1

    fig = go.Figure(go.Pie(
        labels=list(counts.keys()),
        values=list(counts.values()),
        hole=0.4,
        marker_colors=[RED, ORANGE, BLUE, TEAL, "#7F77DD", "#1D9E75", "#888"],
    ))
    fig.update_layout(
        title="Attack Family Distribution",
        height=320, paper_bgcolor="white",
        legend=dict(orientation="v", x=1.0),
    )
    st.plotly_chart(fig, width="stretch", key="attack-distribution")


def enrich_alert(
    alert: dict,
    lgbm,
    scaler,
    shap_exp,
    llm_exp,
    scale_features: bool = False,
    ood_guard=None,
    ood_threshold: float = LIVE_OOD_THRESHOLD,
) -> dict:
    """Run one alert through the same prediction and explanation pipeline as the API."""
    features = alert["features"]
    if scale_features:
        raw_features = np.asarray(features, dtype=np.float32).reshape(-1)
        alert["raw_features"] = raw_features.copy()
        ood_score = ood_guard.score(raw_features) if ood_guard is not None else 1.0
        alert["ood_score"] = ood_score
        if ood_guard is None or ood_score >= ood_threshold:
            alert.update({
                "label": -1,
                "class_name": "Unknown / Out-of-distribution",
                "confidence": 0.0,
                "severity": "Info",
                "ood": True,
                "ood_features": (
                    ood_guard.out_of_range_features(raw_features)
                    if ood_guard is not None else []
                ),
                "llm_summary": (
                    "OOD guard withheld classification; no attack class was assigned "
                    "and no block recommendation was produced."
                ),
            })
            logger.info(
                "live_flow_ood_flagged score=%.4f threshold=%.4f features=%d",
                ood_score, ood_threshold, len(alert["ood_features"]),
            )
            return alert
        if scaler is None:
            raise RuntimeError("Trained feature scaler is unavailable for live capture")
        from data.preprocessing import scale
        features = scale(np.asarray(features, dtype=np.float32).reshape(1, -1), scaler)[0]
        alert["features"] = features

    if lgbm is None:
        return alert
    label, confidence, _ = lgbm.predict_single(features)
    alert["label"] = int(label)
    alert["class_name"] = ACTIVE_LABEL_MAP.get(int(label), "Unknown")
    alert["confidence"] = float(confidence)
    alert["severity"] = get_severity(int(label), float(confidence))

    if is_impossible_network_label(
        label,
        is_ip_flow=alert.get("live_capture", False),
        protocol=alert.get("protocol"),
        src_port=alert.get("source_port"),
        dst_port=alert.get("dest_port"),
        packet_rate=alert.get("packet_rate"),
    ):
        alert.update({
            "class_name": "Needs review",
            "severity": "Review",
            "needs_review": True,
            "impossible_label": True,
            "needs_review_reason": (
                "ARP spoofing is link-layer traffic and cannot be inferred from "
                "this IP flow. Review without blocking."
            ),
            "llm_summary": (
                "The predicted ARP spoofing label is incompatible with this IP flow. "
                "Needs review; no block recommendation."
            ),
            "shap_result": None,
        })
        return alert

    if label > 0 and shap_exp is not None and shap_exp.explainer is not None:
        shap_result = shap_exp.explain_local(features, class_idx=int(label))
        alert["shap_result"] = shap_result
        if llm_exp is not None:
            alert["llm_summary"] = llm_exp.explain(
                shap_result, alert["confidence"], alert["source_ip"]
            )["summary"]
            if is_low_confidence_alert(alert):
                alert["llm_summary"] = make_review_summary(alert["llm_summary"])
    return alert


# ── Main app ─────────────────────────────────────────────────────
def main():
    configure_json_logging(ROOT / "logs")
    inject_css()
    init_state()

    (
        demo_mode, live_mode, interface, flow_timeout,
        bpf_filter, drop_public, demo_hosts_only, demo_hosts_text, ood_threshold,
        source_ip_windows, source_window_packets, source_window_seconds,
        attacker_ips_text, auto_detect_hosts, detected_hosts,
        pause_live_updates, alert_hold_seconds,
        group_repeated_alerts,
        replay_mode, replay_class,
    ) = render_sidebar()
    render_header()
    if demo_mode:
        st.warning("DEMO DATA, NOT REAL TRAFFIC")
    view_column, refresh_column, limit_column = st.columns(3)
    with view_column:
        st.session_state["view"] = st.radio(
            "View mode",
            ["Technical", "Non-Technical"],
            index=0 if st.session_state["view"] == "Technical" else 1,
            horizontal=True,
        )
    with refresh_column:
        refresh = st.slider("Refresh interval (s)", 1, 10, 2)
    with limit_column:
        max_alerts = st.slider("Max alerts shown", 10, 200, 50)
    render_alert_exports()
    st.markdown("---")

    @st.fragment(run_every=1)
    def dashboard_fragment():
        lgbm = st.session_state["lgbm"]
        shap_exp = st.session_state["shap_exp"]
        llm_exp = st.session_state["llm_exp"]
        if not live_mode:
            lgbm, shap_exp, llm_exp = ensure_models_loaded()
        new_alerts = []
        live_config_errors = []
        protected_targets = ()
        network_resolution = None
        if live_mode:
            from dashboard.config_validation import validate_live_capture_settings

            validation_network = resolve_network(
                interface,
                LIVE_MONITOR_IP,
                LIVE_CAPTURE_ALLOWLIST,
                demo_hosts_text,
                attacker_ips_text,
            )
            live_config_errors = validate_live_capture_settings(
                interface=interface,
                flow_timeout=flow_timeout,
                bpf_filter=bpf_filter,
                allowlist=validation_network.allowlist,
                denylist=LIVE_CAPTURE_DENYLIST,
                broadcast_cidrs=LIVE_CAPTURE_BROADCAST_CIDRS,
                drop_public=drop_public,
                capture_promiscuous=LIVE_CAPTURE_PROMISCUOUS,
                demo_hosts_only=demo_hosts_only,
                demo_hosts=demo_hosts_text,
                iot_device_ips=LIVE_IOT_DEVICE_IPS,
                monitor_ip=validation_network.monitor_ip or "",
                ood_threshold=ood_threshold,
                source_ip_windows=source_ip_windows,
                source_window_packets=source_window_packets,
                source_window_seconds=source_window_seconds,
                scan_distinct_hosts=LIVE_SCAN_DISTINCT_HOSTS,
                scan_distinct_ports=LIVE_SCAN_DISTINCT_PORTS,
                scan_window_seconds=LIVE_SCAN_WINDOW_SECONDS,
                brute_force_threshold=LIVE_BRUTE_FORCE_THRESHOLD,
                brute_force_window_seconds=LIVE_BRUTE_FORCE_WINDOW_SECONDS,
                flood_threshold=LIVE_FLOOD_THRESHOLD,
                flood_window_seconds=LIVE_FLOOD_WINDOW_SECONDS,
                flood_source_threshold=LIVE_FLOOD_SOURCE_THRESHOLD,
                slowloris_threshold=LIVE_SLOWLORIS_THRESHOLD,
                slowloris_window_seconds=LIVE_SLOWLORIS_WINDOW_SECONDS,
                slowloris_min_open_seconds=LIVE_SLOWLORIS_MIN_OPEN_SECONDS,
                arp_spoof_threshold=LIVE_ARP_SPOOF_THRESHOLD,
                arp_spoof_window_seconds=LIVE_ARP_SPOOF_WINDOW_SECONDS,
                vulnerability_scan_threshold=LIVE_VULNERABILITY_SCAN_THRESHOLD,
                vulnerability_scan_window_seconds=LIVE_VULNERABILITY_SCAN_WINDOW_SECONDS,
                os_scan_threshold=LIVE_OS_SCAN_THRESHOLD,
                source_alert_rate_limit=LIVE_SOURCE_ALERT_RATE_LIMIT,
                source_alert_window_seconds=LIVE_SOURCE_ALERT_WINDOW_SECONDS,
                capture_stall_seconds=LIVE_CAPTURE_STALL_SECONDS,
                capture_max_restarts=LIVE_CAPTURE_MAX_RESTARTS,
            )
            if live_config_errors:
                st.error("Live capture refused because its configuration is invalid:\n- "
                         + "\n- ".join(live_config_errors))
                previous_capture = st.session_state.get("live_capture")
                if previous_capture is not None:
                    from dashboard.capture_manager import release_shared_capture

                    release_shared_capture(
                        previous_capture.interface,
                        st.session_state["capture_session_id"],
                    )
                    st.session_state["live_capture"] = None
                    st.session_state["live_capture_config"] = None
                lgbm, shap_exp, llm_exp = ensure_models_loaded()
        if live_mode and not live_config_errors:
            from dashboard.live_capture import LivePacketCapture

            network_resolution = resolve_network(
                interface,
                LIVE_MONITOR_IP,
                LIVE_CAPTURE_ALLOWLIST,
                demo_hosts_text,
                attacker_ips_text,
            )
            for warning in network_resolution.warnings:
                st.warning(warning)
            interface_ip = network_resolution.interface_ip
            interface_network = network_resolution.interface_network
            try:
                sidebar_hosts = parse_demo_hosts(demo_hosts_text)
                legacy_hosts = parse_demo_hosts(LIVE_DEMO_HOSTS)
                configured_iot_hosts = parse_iot_device_ips(LIVE_IOT_DEVICE_IPS)
                demo_hosts = combine_host_networks(
                    sidebar_hosts, legacy_hosts, configured_iot_hosts
                )
            except ValueError:
                demo_hosts = ()
                configured_iot_hosts = ()
                sidebar_hosts = ()
            configured_allowlist = network_resolution.allowlist
            allowlist = effective_capture_allowlist(
                configured_allowlist,
                interface_network,
                demo_hosts_only=demo_hosts_only,
                demo_hosts=demo_hosts,
            )
            denylist = parse_networks(LIVE_CAPTURE_DENYLIST)
            broadcast_networks = parse_networks(LIVE_CAPTURE_BROADCAST_CIDRS)
            effective_monitor_ip = network_resolution.monitor_ip or interface_ip
            gateway_ip = network_resolution.gateway_ip
            effective_attacker_ips = tuple(
                address
                for address in network_resolution.attacker_ips
                if address != gateway_ip and address != effective_monitor_ip
            )
            if effective_monitor_ip:
                monitor_network = parse_iot_device_ips(effective_monitor_ip)
                demo_hosts = combine_host_networks(demo_hosts, monitor_network)
                allowlist = effective_capture_allowlist(
                    allowlist,
                    interface_network,
                    demo_hosts_only=demo_hosts_only,
                    demo_hosts=demo_hosts,
                )
            protected_targets = configured_iot_hosts or sidebar_hosts or (
                parse_iot_device_ips(effective_monitor_ip)
                if effective_monitor_ip else ()
            )
            attacker_ips = effective_attacker_ips

            def address_filter(source_ip, dest_ip):
                return flow_is_allowed(
                    source_ip,
                    dest_ip,
                    allowlist=allowlist,
                    denylist=denylist,
                    broadcast_networks=broadcast_networks,
                    drop_public=drop_public,
                    demo_only=demo_hosts_only,
                    demo_hosts=demo_hosts,
                )

            def address_filter_reason(source_ip, dest_ip):
                return flow_filter_reason(
                    source_ip,
                    dest_ip,
                    allowlist=allowlist,
                    denylist=denylist,
                    broadcast_networks=broadcast_networks,
                    drop_public=drop_public,
                    demo_only=demo_hosts_only,
                    demo_hosts=demo_hosts,
                )

            capture_config = (
                interface, flow_timeout, bpf_filter, drop_public,
                demo_hosts_only, demo_hosts_text, source_ip_windows,
                source_window_packets, source_window_seconds,
                LIVE_SCAN_DISTINCT_HOSTS, LIVE_SCAN_DISTINCT_PORTS,
                LIVE_SCAN_WINDOW_SECONDS, LIVE_CAPTURE_PROMISCUOUS,
                LIVE_BRUTE_FORCE_THRESHOLD, LIVE_BRUTE_FORCE_WINDOW_SECONDS,
                LIVE_ARP_SPOOF_THRESHOLD, LIVE_ARP_SPOOF_WINDOW_SECONDS,
                LIVE_SOURCE_ALERT_RATE_LIMIT,
                LIVE_SOURCE_ALERT_WINDOW_SECONDS,
                LIVE_IOT_DEVICE_IPS, effective_monitor_ip, attacker_ips,
                allowlist, protected_targets, interface_ip, gateway_ip,
            )
            from dashboard.capture_manager import acquire_shared_capture

            def create_capture():
                shared_capture = LivePacketCapture(
                    interface,
                    flow_timeout,
                    bpf_filter=bpf_filter,
                    address_filter=address_filter,
                    address_filter_reason=address_filter_reason,
                    promiscuous=LIVE_CAPTURE_PROMISCUOUS,
                    source_ip_windows=source_ip_windows,
                    source_window_packets=source_window_packets,
                    source_window_seconds=source_window_seconds,
                    scan_distinct_hosts=LIVE_SCAN_DISTINCT_HOSTS,
                    scan_distinct_ports=LIVE_SCAN_DISTINCT_PORTS,
                    scan_window_seconds=LIVE_SCAN_WINDOW_SECONDS,
                    brute_force_threshold=LIVE_BRUTE_FORCE_THRESHOLD,
                    brute_force_window_seconds=LIVE_BRUTE_FORCE_WINDOW_SECONDS,
                    flood_threshold=LIVE_FLOOD_THRESHOLD,
                    flood_window_seconds=LIVE_FLOOD_WINDOW_SECONDS,
                    flood_source_threshold=LIVE_FLOOD_SOURCE_THRESHOLD,
                    slowloris_threshold=LIVE_SLOWLORIS_THRESHOLD,
                    slowloris_window_seconds=LIVE_SLOWLORIS_WINDOW_SECONDS,
                    slowloris_min_open_seconds=LIVE_SLOWLORIS_MIN_OPEN_SECONDS,
                    arp_spoof_threshold=LIVE_ARP_SPOOF_THRESHOLD,
                    arp_spoof_window_seconds=LIVE_ARP_SPOOF_WINDOW_SECONDS,
                    vulnerability_scan_threshold=LIVE_VULNERABILITY_SCAN_THRESHOLD,
                    vulnerability_scan_window_seconds=LIVE_VULNERABILITY_SCAN_WINDOW_SECONDS,
                    os_scan_threshold=LIVE_OS_SCAN_THRESHOLD,
                    scan_allowlist=allowlist,
                    protected_targets=protected_targets,
                    excluded_ips=(gateway_ip,) if gateway_ip else (),
                    attacker_ips=attacker_ips,
                    local_addresses=(interface_ip,) if interface_ip else (),
                    session_id=st.session_state["capture_session_id"],
                    stall_timeout_seconds=LIVE_CAPTURE_STALL_SECONDS,
                    max_restart_retries=LIVE_CAPTURE_MAX_RESTARTS,
                )
                shared_capture.arp_allowlist = allowlist
                shared_capture.arp_denylist = denylist
                shared_capture.arp_broadcast_networks = broadcast_networks
                shared_capture.arp_drop_public = drop_public
                shared_capture.arp_demo_only = demo_hosts_only
                shared_capture.arp_demo_hosts = demo_hosts
                return shared_capture

            capture = acquire_shared_capture(
                interface,
                capture_config,
                st.session_state["capture_session_id"],
                create_capture,
            )
            st.session_state["live_capture"] = capture
            st.session_state["live_capture_config"] = capture_config
            capture.network_resolution = {
                "monitor_ip": network_resolution.monitor_ip,
                "allowlist": [str(item) for item in allowlist],
                "demo_hosts": [str(item) for item in demo_hosts],
                "attacker_ips": list(attacker_ips),
                "gateway_ip": gateway_ip,
                "sources": network_resolution.sources,
                "warnings": list(network_resolution.warnings),
            }
            lgbm, shap_exp, llm_exp = ensure_models_loaded()
            if capture.error:
                st.error(capture.error)
            if capture.running:
                st.info(f"Capturing live packets on `{capture.interface}`; completed flows appear after {flow_timeout:g}s of inactivity.")
            stalled_seconds = capture.seconds_since_last_packet()
            if (
                capture.stalled
                and stalled_seconds is not None
            ):
                st.warning(
                    "Live capture is stalled: no packets have arrived in "
                    f"{int(stalled_seconds)} seconds. The sniffer is being "
                    "restarted automatically."
                )
            if (
                capture.metrics.get("packets_dropped_allowlist_miss", 0) >= 100
                and capture.metrics.get("packets_accepted", 0) == 0
            ):
                st.warning(
                    "Capture allowlist may be excluding all traffic: "
                    "XAI_IDS_CAPTURE_ALLOWLIST does not match any accepted "
                    "packets. Check the configured CIDR or selected demo host IPs."
                )
            if should_poll_live_updates(pause_live_updates):
                for rule in capture.poll_rule_alerts():
                    new_alert = make_rule_alert(rule)
                    _add_protected_target_explanation(new_alert, protected_targets)
                    new_alerts.append(new_alert)
            completed_flows = (
                capture.poll_completed()
                if should_poll_live_updates(pause_live_updates)
                else []
            )
            for flow in completed_flows:
                src_ip, src_port = flow.forward_endpoint
                endpoints = list(flow.key[:2])
                dst_ip, dst_port = endpoints[0] if endpoints[0] != flow.forward_endpoint else endpoints[1]
                flow_features = flow.to_features()
                packet_rate = (
                    flow.packet_count / (flow.last_seen - flow.first_seen)
                    if flow.last_seen > flow.first_seen else 0.0
                )
                alert = {
                    "timestamp": datetime.fromtimestamp(flow.last_seen).strftime("%H:%M:%S.%f")[:12],
                    "source_ip": src_ip, "dest_ip": dst_ip,
                    "label": 0, "class_name": "Unclassified", "confidence": 0.0,
                    "severity": "Normal", "features": flow_features,
                    "shap_result": None, "lime_result": None, "llm_summary": None,
                    "source_port": src_port, "dest_port": dst_port, "live_capture": True,
                    "protocol": flow.packets[0].protocol if flow.packets else None,
                    "packet_rate": packet_rate,
                    "ood_threshold": ood_threshold,
                    "protected_target_ip": _protected_target_for_alert(
                        {"source_ip": src_ip, "dest_ip": dst_ip},
                        protected_targets,
                    ),
                }
                try:
                    enriched = enrich_alert(
                        alert, lgbm, st.session_state["scaler"], shap_exp, llm_exp,
                        scale_features=True,
                        ood_guard=st.session_state["ood_guard"],
                        ood_threshold=ood_threshold,
                    )
                    _add_protected_target_explanation(enriched, protected_targets)
                    new_alerts.append(enriched)
                except Exception:
                    logger.exception("live_capture_inference_failed")
                    alert["llm_summary"] = "Prediction unavailable; review service logs."
                    _add_protected_target_explanation(alert, protected_targets)
                    new_alerts.append(alert)
        elif replay_mode:
            if st.session_state.get("live_capture") is not None:
                from dashboard.capture_manager import release_shared_capture

                release_shared_capture(
                    st.session_state["live_capture"].interface,
                    st.session_state["capture_session_id"],
                )
                st.session_state["live_capture"] = None
                st.session_state["live_capture_config"] = None
            from dashboard.replay import iter_replay_rows, make_replay_alert

            if st.session_state.get("replay_iterator_class") != replay_class:
                st.session_state["replay_iterator_class"] = replay_class
                st.session_state["replay_iterator"] = iter_replay_rows(
                    class_name=replay_class,
                    max_rows=1,
                    scaler=st.session_state.get("scaler"),
                )
            try:
                row = next(st.session_state["replay_iterator"])
                st.session_state["replay_sequence"] += 1
                replay_alert = make_replay_alert(
                    row, st.session_state["replay_sequence"]
                )
                new_alerts.append(
                    enrich_alert(
                        replay_alert, lgbm, None, shap_exp, llm_exp,
                    )
                )
            except StopIteration:
                st.info(f"No held-out rows available for {replay_class}.")
                st.session_state["replay_iterator"] = None
            except Exception:
                logger.exception("replay_inference_failed")
                st.error(f"Replay could not load {replay_class}; check the dataset logs.")
                st.session_state["replay_iterator"] = None
        elif demo_mode:
            if st.session_state.get("live_capture") is not None:
                from dashboard.capture_manager import release_shared_capture

                release_shared_capture(
                    st.session_state["live_capture"].interface,
                    st.session_state["capture_session_id"],
                )
                st.session_state["live_capture"] = None
                st.session_state["live_capture_config"] = None
            alert = generate_demo_alert()
            try:
                new_alerts.append(enrich_alert(alert, lgbm, None, shap_exp, llm_exp))
            except Exception:
                logger.exception("demo_inference_failed")
                alert["llm_summary"] = "Explanation unavailable; review service logs."
                new_alerts.append(alert)
        elif st.session_state.get("live_capture") is not None:
            from dashboard.capture_manager import release_shared_capture

            release_shared_capture(
                st.session_state["live_capture"].interface,
                st.session_state["capture_session_id"],
            )
            st.session_state["live_capture"] = None
            st.session_state["live_capture_config"] = None

        ood_batch_count = sum(alert.get("ood", False) for alert in new_alerts)
        if ood_batch_count:
            logger.info("live_ood_flows_flagged=%d", ood_batch_count)

        recent_ml_alerts = st.session_state.setdefault("recent_ml_alerts", {})
        recent_source_alerts = st.session_state.setdefault(
            "recent_source_alerts", OrderedDict()
        )
        for alert in new_alerts:
            _add_protected_target_explanation(alert, protected_targets if live_mode else ())
            if dedupe_ml_alert(alert, recent_ml_alerts):
                continue
            alert.setdefault("alert_id", make_alert_id())
            if alert.get("rule_alert") and alert.get("alert_update"):
                replaced = False
                for index, existing_alert in enumerate(st.session_state["alerts"]):
                    if existing_alert.get("alert_id") == alert["alert_id"]:
                        alert["alert_recorded_at"] = datetime.now().astimezone().isoformat(
                            timespec="milliseconds"
                        )
                        st.session_state["alerts"][index] = alert
                        persist_alert(alert, ROOT / "logs" / "alerts.sqlite")
                        replaced = True
                        break
                if replaced:
                    continue
            if alert.get("rule_alert"):
                related_ids = set(alert.get("correlated_alert_ids") or ())
                for related_alert in st.session_state["alerts"]:
                    if related_alert.get("alert_id") in related_ids:
                        related_alert["correlation_id"] = alert.get("correlation_id")
                        if alert.get("severity") == "Critical":
                            related_alert["severity"] = "Critical"
                        persist_alert(related_alert, ROOT / "logs" / "alerts.sqlite")
                for related_id in related_ids:
                    update_alert_correlation(
                        related_id,
                        alert["correlation_id"],
                        ROOT / "logs" / "alerts.sqlite",
                        severity=(
                            "Critical"
                            if alert.get("severity") == "Critical"
                            else None
                        ),
                    )
            if alert.get("live_capture") and rate_limit_ml_alert(
                alert, recent_source_alerts
            ):
                alert["alert_recorded_at"] = datetime.now().astimezone().isoformat(
                    timespec="milliseconds"
                )
                alert["withheld_reason"] = (
                    "per-source ML alert rate limit exceeded"
                )
                st.session_state["n_withheld"] += 1
                append_withheld_alert_log(alert)
                persist_alert(alert, ROOT / "logs" / "alerts.sqlite")
                logger.warning(
                    "alert withheld",
                    extra={
                        "event": "alert_rate_limited",
                        "alert_id": alert["alert_id"],
                    },
                )
                continue
            st.session_state["alerts"].append(alert)
            st.session_state["n_processed"] += 1
            if should_hide_noisy_alert(alert):
                st.session_state["n_withheld"] += 1
                append_withheld_alert_log(alert)
            if alert.get("ood"):
                st.session_state["n_ood"] += 1
            if alert["label"] > 0 and not alert.get("needs_review"):
                st.session_state["n_detected"] += 1
            alert["alert_recorded_at"] = datetime.now().astimezone().isoformat(
                timespec="milliseconds"
            )
            persist_alert(alert, ROOT / "logs" / "alerts.sqlite")
            logger.info(
                "alert recorded",
                extra={
                    "event": "alert_recorded",
                    "alert_id": alert["alert_id"],
                    "session_id": alert.get("session_id"),
                    "capture_started_at": alert.get("capture_started_at"),
                    "first_packet_captured_at": alert.get("first_packet_captured_at"),
                    "first_rule_threshold_at": alert.get("first_rule_threshold_at"),
                    "rule_threshold_crossed_at": alert.get(
                        "rule_threshold_crossed_at"
                    ),
                    "rule_alert_queued_at": alert.get("rule_alert_queued_at"),
                    "alert_recorded_at": alert["alert_recorded_at"],
                },
            )
        active_capture = st.session_state.get("live_capture")
        if active_capture is not None:
            shared_rule_alerts = {
                item.get("alert_id"): item
                for item in active_capture.rule_alert_history
            }
            for existing_alert in st.session_state["alerts"]:
                shared_alert = shared_rule_alerts.get(existing_alert.get("alert_id"))
                if (
                    shared_alert
                    and shared_alert.get("correlation_id")
                    and existing_alert.get("correlation_id")
                    != shared_alert["correlation_id"]
                ):
                    existing_alert["correlation_id"] = shared_alert["correlation_id"]
                    if shared_alert.get("severity") == "Critical":
                        existing_alert["severity"] = "Critical"
                    persist_alert(existing_alert, ROOT / "logs" / "alerts.sqlite")
        st.session_state["alerts"] = retain_alerts(
            st.session_state["alerts"],
            max_alerts,
            alert_hold_seconds,
        )
        if st.session_state.get("live_capture") is not None:
            st.session_state["live_capture"].metrics["flows_withheld"] = st.session_state["n_withheld"]
            st.session_state["live_capture"].metrics["rule_alerts_raised"] = (
                st.session_state["live_capture"].metrics.get("rule_alerts_raised", 0)
            )
            active_capture = st.session_state["live_capture"]
            capture_status = (
                "stalled" if active_capture.stalled
                else "running" if active_capture.running
                else "error" if active_capture.error else "stopped"
            )
            publish_capture_status(
                capture_status_path(ROOT / "logs" / "capture_status.json"),
                {
                    "capture_status": capture_status,
                    "capture_error": active_capture.error,
                    "model_loaded": st.session_state["lgbm"] is not None,
                    "ood_reference_loaded": st.session_state["ood_guard"] is not None,
                    "last_packet_time": active_capture.last_packet_time,
                    "seconds_since_last_packet": (
                        active_capture.seconds_since_last_packet()
                    ),
                    "restart_count": active_capture.restart_count,
                    "stall_restart_count": active_capture.stall_restart_count,
                    "alert_count": st.session_state["n_detected"],
                    "withheld_count": st.session_state["n_withheld"],
                    "capture_metrics": dict(active_capture.metrics),
                },
            )
        else:
            publish_capture_status(
                capture_status_path(ROOT / "logs" / "capture_status.json"),
                {
                    "capture_status": (
                        "error" if live_config_errors else "stopped"
                    ),
                    "capture_error": "; ".join(live_config_errors) or None,
                    "model_loaded": st.session_state["lgbm"] is not None,
                    "ood_reference_loaded": st.session_state["ood_guard"] is not None,
                    "last_packet_time": None,
                    "alert_count": st.session_state["n_detected"],
                    "withheld_count": st.session_state["n_withheld"],
                    "capture_metrics": {},
                },
            )

        render_metrics_panel()
        st.markdown("---")

        col_left, col_right = st.columns([2, 1])
        with col_left:
            render_alert_stream(
                st.session_state["alerts"],
                st.session_state["view"],
                group_repeated_alerts=group_repeated_alerts,
            )
        with col_right:
            render_global_shap()
            render_attack_distribution(st.session_state["alerts"])

    dashboard_fragment()


if __name__ == "__main__":
    main()
