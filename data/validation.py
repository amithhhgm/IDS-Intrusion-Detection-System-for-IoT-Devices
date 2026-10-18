"""Dataset validation and reporting for the training boundary."""

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import LABEL_COL, LABEL_MAP, RESULT_DIR
from data.schema import FEATURE_NAMES

logger = logging.getLogger(__name__)


def validate_dataset(df: pd.DataFrame, save: bool = True) -> dict:
    """Build a non-destructive validation report before preprocessing."""
    feature_frame = df.reindex(columns=FEATURE_NAMES)
    numeric_frame = feature_frame.apply(pd.to_numeric, errors="coerce")
    raw_values = numeric_frame.to_numpy(dtype=np.float64)
    finite_values = raw_values[np.isfinite(raw_values)]

    report = {
        "rows": int(len(df)),
        "columns": int(len(FEATURE_NAMES)),
        "feature_names": list(FEATURE_NAMES),
        "dtypes": {name: str(df[name].dtype) if name in df else "missing" for name in FEATURE_NAMES},
        "missing_columns": [name for name in FEATURE_NAMES if name not in df.columns],
        "nan_values": int(np.isnan(raw_values).sum()),
        "positive_infinity_values": int(np.isposinf(raw_values).sum()),
        "negative_infinity_values": int(np.isneginf(raw_values).sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "constant_features": [
            name for name in FEATURE_NAMES
            if name in df.columns and numeric_frame[name].nunique(dropna=True) <= 1
        ],
        "class_distribution": {
            str(int(label)): int(count)
            for label, count in df[LABEL_COL].value_counts().sort_index().items()
        } if LABEL_COL in df else {},
        "numeric_summary": {},
        "suspicious_extreme_values": int(np.sum(np.abs(finite_values) > 1e12)),
    }

    for name in FEATURE_NAMES:
        values = numeric_frame[name].dropna().to_numpy(dtype=np.float64)
        finite = values[np.isfinite(values)]
        if len(finite):
            report["numeric_summary"][name] = {
                "min": float(np.min(finite)), "max": float(np.max(finite)),
                "mean": float(np.mean(finite)),
            }

    logger.info(
        "\n## DATASET VALIDATION\nRows: %s\nFeatures: %s\nClasses: %s\n"
        "NaN values: %s\n+Inf values: %s\n-Inf values: %s\n"
        "Duplicate rows: %s\nConstant features: %s",
        report["rows"], report["columns"], len(report["class_distribution"]),
        report["nan_values"], report["positive_infinity_values"],
        report["negative_infinity_values"], report["duplicate_rows"],
        len(report["constant_features"]),
    )

    if save:
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        with (RESULT_DIR / "dataset_validation.json").open("w") as handle:
            json.dump(report, handle, indent=2)
        labels = [LABEL_MAP.get(int(label), str(label)) for label in report["class_distribution"]]
        counts = list(report["class_distribution"].values())
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.bar(labels, counts, color="#1f77b4")
        ax.set_ylabel("Rows")
        ax.set_title("CICIoT2023 class distribution")
        ax.tick_params(axis="x", rotation=75)
        fig.tight_layout()
        fig.savefig(RESULT_DIR / "class_distribution.png", dpi=150)
        plt.close(fig)
    return report