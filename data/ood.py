"""Training-distribution reference for live out-of-distribution checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from config import MODEL_DIR
from data.schema import FEATURE_NAMES


@dataclass
class FeatureOODGuard:
    """Per-feature training percentiles used to flag unusual live vectors."""

    lower: np.ndarray
    upper: np.ndarray
    feature_names: tuple[str, ...] = tuple(FEATURE_NAMES)

    @classmethod
    def fit(cls, training_features: np.ndarray) -> "FeatureOODGuard":
        values = np.asarray(training_features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"Expected training data with {len(FEATURE_NAMES)} features")
        values = np.where(np.isfinite(values), values, np.nan)
        lower, upper = np.nanpercentile(values, [1, 99], axis=0)
        lower = np.nan_to_num(lower, nan=0.0)
        upper = np.nan_to_num(upper, nan=0.0)
        return cls(lower=lower, upper=upper)

    def score(self, features: np.ndarray) -> float:
        values = np.asarray(features, dtype=np.float64).reshape(-1)
        if values.size != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {values.size}")
        outside = (~np.isfinite(values)) | (values < self.lower) | (values > self.upper)
        return float(np.mean(outside))

    def out_of_range_features(self, features: np.ndarray) -> list[str]:
        values = np.asarray(features, dtype=np.float64).reshape(-1)
        if values.size != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {values.size}")
        outside = (~np.isfinite(values)) | (values < self.lower) | (values > self.upper)
        return [name for name, flagged in zip(self.feature_names, outside) if flagged]

    def save(self, path: Path | None = None) -> Path:
        path = path or MODEL_DIR / "live_ood_reference.pkl"
        joblib.dump(self, path)
        return path


def load_ood_guard(path: Path | None = None) -> FeatureOODGuard:
    path = path or MODEL_DIR / "live_ood_reference.pkl"
    guard = joblib.load(path)
    if not isinstance(guard, FeatureOODGuard):
        raise TypeError("Saved OOD reference has an unexpected type")
    return guard