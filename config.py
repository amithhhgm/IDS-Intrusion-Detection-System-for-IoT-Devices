"""XAI-IDS: Central Configuration — all hyperparameters, paths, settings."""
import os
from pathlib import Path
import math

ROOT = Path(__file__).parent
DATA_DIR   = ROOT / "raw_data"
PROC_DIR   = ROOT / "processed"
MODEL_DIR  = ROOT / "saved_models"
RESULT_DIR = ROOT / "results"
LOG_DIR    = ROOT / "logs"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
for d in [DATA_DIR, PROC_DIR, MODEL_DIR, RESULT_DIR, LOG_DIR, ARTIFACT_DIR, REPORT_DIR]:
    d.mkdir(exist_ok=True)

DATASETS = {
    "ciciot2023": {"path": DATA_DIR / "ciciot2023", "role": "train",
        "url": "https://www.unb.ca/cic/datasets/iotdataset-2023.html"},
    "ton_iot": {"path": DATA_DIR / "ton_iot", "role": "test",
        "url": "https://research.unsw.edu.au/projects/toniot-datasets"},
    "nsl_kdd": {"path": DATA_DIR / "nsl_kdd", "role": "test",
        "url": "https://www.unb.ca/cic/datasets/nsl.html"},
}

N_FEATURES   = 78
WINDOW_SIZE  = 10
LABEL_COL    = "label"
RANDOM_SEED  = 42
RANDOM_STATE = 42

TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.80, 0.10, 0.10
N_FOLDS = 5

SMOTE_K_NEIGHBORS = 5
ENN_N_NEIGHBORS   = 3

# ── CICIOT2023 memory-safety control ──────────────────────────────
# Real CICIOT2023 is ~8-15GB across hundreds of per-attack CSV files.
# Capping rows read per file keeps loading well within typical laptop RAM
# while still preserving real signal from every attack category.
CICIOT_MAX_ROWS_PER_FILE = 5000
DEV_MODE = True
DEV_MAX_ROWS_PER_FILE = 100
TEST_SIZE = 0.10
VALIDATION_SIZE = 0.10
SHAP_SAMPLE_SIZE = 1000
LIME_SAMPLE_SIZE = 1

LGBM_PARAMS = {
    "objective": "multiclass", "num_class": 34, "num_leaves": 127, "max_depth": 8,
    "learning_rate": 0.05, "n_estimators": 500, "feature_fraction": 0.80,
    "bagging_fraction": 0.80, "bagging_freq": 5, "lambda_l1": 0.1, "lambda_l2": 0.1,
    "class_weight": "balanced", "n_jobs": -1, "random_state": RANDOM_STATE, "verbose": -1,
}
LGBM_EARLY_STOP = 20

CNN_LSTM = {
    "conv1_filters": 64, "conv2_filters": 128, "kernel_size": 3, "lstm_units": 128,
    "attention_heads": 4, "dense1_units": 256, "dense2_units": 64, "dropout_rate": 0.30,
    "num_classes": 34, "learning_rate": 0.001, "batch_size": 256, "epochs": 20,
    "patience": 5, "optimizer": "adam",
}

FEDERATED = {
    "n_clients": 3, "n_rounds": 10, "local_epochs": 5, "fraction_fit": 1.0,
    "fraction_evaluate": 1.0, "fedprox_mu": 0.001, "server_address": "localhost:8080",
    "dirichlet_alpha": 0.5,
}

DP = {
    "enabled": True, "epsilon": 5.0, "delta": 1e-5,
    "max_grad_norm": 5.0, "noise_multiplier": 1.1, "secure_mode": True,
}

ADWIN = {"delta": 0.002, "min_window_length": 300, "buffer_size": 5000, "drift_threshold": 0.05}

SHAP = {"top_k": 5, "cache_size": 1000, "agreement_threshold": 0.80}
LIME = {"num_samples": 500, "num_features": 10, "kernel_width": 0.25}

ONNX = {"opset_version": 13, "quantize": True, "model_path": MODEL_DIR / "lightgbm_int8.onnx"}

LLM = {"model": os.getenv("GEMINI_MODEL", "gemini-3.8-flash"), "max_tokens": 300, "api_key_env": "GEMINI_API_KEY",
       "cache_responses": True, "cache_path": MODEL_DIR / "llm_cache.json"}

DASHBOARD = {"port": 8501, "refresh_interval": 2, "max_alerts": 100}

# ── Live capture safety controls ──────────────────────────────────
LIVE_CONFIG_ERRORS: list[str] = []


def _env_alias(primary: str, legacy: str, default: str = "") -> str:
    value = os.getenv(primary)
    if value is None:
        value = os.getenv(legacy, default)
    return value.strip()


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    LIVE_CONFIG_ERRORS.append(f"{name} must be a boolean (true/false)")
    return default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        LIVE_CONFIG_ERRORS.append(f"{name} must be an integer")
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError:
        LIVE_CONFIG_ERRORS.append(f"{name} must be a number")
        return default
    if not math.isfinite(parsed):
        LIVE_CONFIG_ERRORS.append(f"{name} must be finite")
        return default
    return parsed


LIVE_CAPTURE_BPF = os.getenv("XAI_IDS_CAPTURE_BPF", "").strip()
LIVE_CAPTURE_INTERFACE = _env_alias(
    "CAPTURE_INTERFACE", "XAI_IDS_CAPTURE_INTERFACE"
)
LIVE_CAPTURE_ALLOWLIST = os.getenv(
    "CAPTURE_ALLOWLIST", os.getenv("XAI_IDS_CAPTURE_ALLOWLIST", "")
)
LIVE_CAPTURE_DENYLIST = os.getenv("XAI_IDS_CAPTURE_DENYLIST", "")
LIVE_CAPTURE_BROADCAST_CIDRS = os.getenv(
    "XAI_IDS_CAPTURE_BROADCAST_CIDRS", "255.255.255.255/32"
)
LIVE_CAPTURE_DROP_PUBLIC = _env_bool("XAI_IDS_DROP_PUBLIC", True)
LIVE_CAPTURE_PROMISCUOUS = _env_bool("XAI_IDS_CAPTURE_PROMISCUOUS", False)
LIVE_CAPTURE_MODE = _env_bool("XAI_IDS_LIVE_CAPTURE_MODE", False)
LIVE_CAPTURE_SOURCE_IP_WINDOWS = _env_bool("XAI_IDS_SOURCE_IP_WINDOWS", False)
LIVE_SOURCE_WINDOW_PACKETS = _env_int("XAI_IDS_SOURCE_WINDOW_PACKETS", 10)
LIVE_SOURCE_WINDOW_SECONDS = _env_float("XAI_IDS_SOURCE_WINDOW_SECONDS", 2.0)
LIVE_SCAN_DISTINCT_HOSTS = _env_int("XAI_IDS_SCAN_DISTINCT_HOSTS", 5)
LIVE_SCAN_DISTINCT_PORTS = _env_int("XAI_IDS_SCAN_DISTINCT_PORTS", 10)
LIVE_SCAN_WINDOW_SECONDS = _env_float("XAI_IDS_SCAN_WINDOW_SECONDS", 2.0)
LIVE_BRUTE_FORCE_THRESHOLD = _env_int("XAI_IDS_BRUTE_FORCE_THRESHOLD", 5)
LIVE_BRUTE_FORCE_WINDOW_SECONDS = _env_float(
    "XAI_IDS_BRUTE_FORCE_WINDOW_SECONDS", 10.0
)
LIVE_FLOOD_THRESHOLD = _env_int("XAI_IDS_FLOOD_THRESHOLD", 100)
LIVE_FLOOD_WINDOW_SECONDS = _env_float("XAI_IDS_FLOOD_WINDOW_SECONDS", 2.0)
LIVE_FLOOD_SOURCE_THRESHOLD = _env_int("XAI_IDS_FLOOD_SOURCE_THRESHOLD", 3)
LIVE_SLOWLORIS_THRESHOLD = _env_int("XAI_IDS_SLOWLORIS_THRESHOLD", 10)
LIVE_SLOWLORIS_WINDOW_SECONDS = _env_float(
    "XAI_IDS_SLOWLORIS_WINDOW_SECONDS", 30.0
)
LIVE_SLOWLORIS_MIN_OPEN_SECONDS = _env_float(
    "XAI_IDS_SLOWLORIS_MIN_OPEN_SECONDS", 5.0
)
LIVE_ARP_SPOOF_THRESHOLD = _env_int("XAI_IDS_ARP_SPOOF_THRESHOLD", 3)
LIVE_ARP_SPOOF_WINDOW_SECONDS = _env_float(
    "XAI_IDS_ARP_SPOOF_WINDOW_SECONDS", 10.0
)
LIVE_VULNERABILITY_SCAN_THRESHOLD = _env_int(
    "XAI_IDS_VULNERABILITY_SCAN_THRESHOLD", 30
)
LIVE_VULNERABILITY_SCAN_WINDOW_SECONDS = _env_float(
    "XAI_IDS_VULNERABILITY_SCAN_WINDOW_SECONDS", 30.0
)
LIVE_OS_SCAN_THRESHOLD = _env_int("XAI_IDS_OS_SCAN_THRESHOLD", 5)
LIVE_SOURCE_ALERT_RATE_LIMIT = _env_int("XAI_IDS_SOURCE_ALERT_RATE_LIMIT", 20)
LIVE_SOURCE_ALERT_WINDOW_SECONDS = _env_float("XAI_IDS_SOURCE_ALERT_WINDOW_SECONDS", 60.0)
LIVE_CAPTURE_STALL_SECONDS = _env_int("XAI_IDS_CAPTURE_STALL_SECONDS", 10)
LIVE_CAPTURE_MAX_RESTARTS = _env_int("XAI_IDS_CAPTURE_MAX_RESTARTS", 5)
LIVE_ALERT_HOLD_SECONDS = _env_float("XAI_IDS_ALERT_HOLD_SECONDS", 60.0)
LIVE_MODEL_PATH = os.getenv("XAI_IDS_LIVE_MODEL_PATH", "").strip()
LIVE_DEMO_HOSTS = os.getenv("DEMO_HOSTS", os.getenv("XAI_IDS_DEMO_HOSTS", ""))
LIVE_IOT_DEVICE_IPS = os.getenv("XAI_IDS_IOT_DEVICE_IPS", "")
LIVE_MONITOR_IP = _env_alias("MONITOR_IP", "XAI_IDS_MONITOR_IP")
LIVE_DEMO_HOSTS_ONLY = _env_bool("XAI_IDS_DEMO_HOSTS_ONLY", True)
LIVE_OOD_THRESHOLD = _env_float("XAI_IDS_OOD_THRESHOLD", 0.10)

# ── Real CICIOT2023 taxonomy (34 classes: Normal + 33 attack types) ──
# Matches the actual folder structure found in the official CICIOT2023
# CSV/ directory: 0 = Benign_Final, 1-33 = one folder per attack type.
LABEL_MAP = {
    0:  "Normal",
    # DDoS family (12 types)
    1:  "DDoS-ACK_Fragmentation",
    2:  "DDoS-HTTP_Flood",
    3:  "DDoS-ICMP_Flood",
    4:  "DDoS-ICMP_Fragmentation",
    5:  "DDoS-PSHACK_Flood",
    6:  "DDoS-RSTFIN_Flood",
    7:  "DDoS-SlowLoris",
    8:  "DDoS-SYN_Flood",
    9:  "DDoS-SynonymousIP_Flood",
    10: "DDoS-TCP_Flood",
    11: "DDoS-UDP_Flood",
    12: "DDoS-UDP_Fragmentation",
    # DoS family (4 types)
    13: "DoS-HTTP_Flood",
    14: "DoS-SYN_Flood",
    15: "DoS-TCP_Flood",
    16: "DoS-UDP_Flood",
    # Mirai botnet family (3 types)
    17: "Mirai-Greeth_Flood",
    18: "Mirai-Greip_Flood",
    19: "Mirai-UDP_Plain",
    # Reconnaissance family (4 types)
    20: "Recon-HostDiscovery",
    21: "Recon-OS_Scan",
    22: "Recon-PingSweep",
    23: "Recon-PortScan",
    # Web / application attacks (5 types)
    24: "BrowserHijacking",
    25: "CommandInjection",
    26: "SqlInjection",
    27: "Uploading_Attack",
    28: "XSS",
    # Brute force (1 type)
    29: "DictionaryBruteForce",
    # Spoofing / MITM (2 types)
    30: "DNS_Spoofing",
    31: "MITM-ArpSpoofing",
    # Other (2 types)
    32: "Backdoor_Malware",
    33: "VulnerabilityScan",
}
LABEL_ID_MAP = {v: k for k, v in LABEL_MAP.items()}
N_CLASSES = len(LABEL_MAP)

ATTACK_FAMILY = {
    "Normal":            [0],
    "DDoS":              list(range(1, 13)),
    "DoS":               list(range(13, 17)),
    "Mirai Botnet":      list(range(17, 20)),
    "Reconnaissance":    list(range(20, 24)),
    "Web/App Attacks":   list(range(24, 29)),
    "Brute Force":       [29],
    "Spoofing/MITM":     [30, 31],
    "Other":             [32, 33],
}
