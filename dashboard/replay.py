"""Bounded replay of held-out CICIoT2023 feature rows."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import DATA_DIR, LABEL_MAP, RANDOM_STATE
from data.loader import _unify_schema
from data.schema import CICIOT_COL_MAP, CICIOT_FOLDER_LABEL_MAP, FEATURE_NAMES

REPLAY_FOLDERS = (
    "Backdoor_Malware",
    "BrowserHijacking",
    "CommandInjection",
    "DNS_Spoofing",
    "SqlInjection",
    "XSS",
    "Uploading_Attack",
    "Mirai-greeth_flood",
    "Mirai-greip_flood",
    "Mirai-udpplain",
    "DDoS-ICMP_Fragmentation",
    "DDoS-UDP_Fragmentation",
    "Benign_Final",
)


def _test_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if len(frame) < 2:
        return frame
    _, test = train_test_split(
        frame,
        test_size=0.20,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    return test


def iter_replay_rows(
    data_root: Optional[Path] = None,
    class_name: str = "Benign_Final",
    max_rows: int = 1,
    scaler=None,
) -> Iterator[dict]:
    """Yield real held-out rows for one supported CICIoT2023 class.

    SMOTE-ENN is intentionally not applied: it is training-only and must never
    alter held-out replay examples. The deterministic per-class split mirrors
    the project's 80/20 held-out split for class-stratified data.
    """
    if class_name not in REPLAY_FOLDERS:
        raise ValueError(f"Unsupported replay class: {class_name}")
    csv_root = (data_root or DATA_DIR / "ciciot2023") / "CSV"
    folder = csv_root / class_name
    if not folder.is_dir():
        raise FileNotFoundError(f"CICIoT2023 replay folder not found: {folder}")
    remaining = max_rows
    for csv_path in sorted(folder.glob("*.csv")):
        if remaining <= 0:
            return
        frame = pd.read_csv(csv_path, nrows=max(remaining * 5, remaining), low_memory=False)
        held_out = _test_rows(_unify_schema(frame, CICIOT_COL_MAP))
        label_id = CICIOT_FOLDER_LABEL_MAP[class_name]
        for raw_features in held_out[FEATURE_NAMES].to_numpy(dtype=np.float32)[:remaining]:
            features = raw_features
            if scaler is not None:
                from data.preprocessing import scale

                features = scale(raw_features.reshape(1, -1), scaler)[0]
            yield {
                "features": np.asarray(features, dtype=np.float32),
                "raw_features": raw_features,
                "replay_source": "CICIoT2023 Replay",
                "source_label": LABEL_MAP[label_id],
                "ground_truth_label": label_id,
                "ground_truth_class": LABEL_MAP[label_id],
            }
        remaining -= min(len(held_out), remaining)


def replay_class_counts(
    data_root: Optional[Path] = None,
    max_rows_per_class: Optional[int] = None,
) -> dict[str, int]:
    """Return held-out row counts available for every supported replay class."""
    counts: dict[str, int] = {}
    for class_name in REPLAY_FOLDERS:
        csv_root = (data_root or DATA_DIR / "ciciot2023") / "CSV"
        folder = csv_root / class_name
        total = 0
        for csv_path in sorted(folder.glob("*.csv")):
            frame = pd.read_csv(csv_path, low_memory=False)
            total += len(_test_rows(_unify_schema(frame, CICIOT_COL_MAP)))
            if max_rows_per_class is not None and total >= max_rows_per_class:
                total = min(total, max_rows_per_class)
                break
        counts[class_name] = total
    return counts


def make_replay_alert(row: dict, sequence: int) -> dict:
    """Build the common alert shape while retaining ground-truth metadata."""
    return {
        "timestamp": pd.Timestamp.now().strftime("%H:%M:%S.%f")[:12],
        "source_ip": "replay-source",
        "dest_ip": "replay-target",
        "traffic_label": "Replay",
        "replay_source": row["replay_source"],
        "replay_source_label": row["source_label"],
        "ground_truth_label": row["ground_truth_label"],
        "ground_truth_class": row["ground_truth_class"],
        "label": 0,
        "class_name": "Unclassified",
        "confidence": 0.0,
        "severity": "Normal",
        "features": row["features"],
        "raw_features": row.get("raw_features"),
        "shap_result": None,
        "lime_result": None,
        "llm_summary": None,
        "replay": True,
        "replay_sequence": sequence,
        "alert_id": f"replay-{sequence}",
    }
