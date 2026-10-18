"""Predict and explain one CICIoT2023 feature row."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import LABEL_MAP, MODEL_DIR
from data.loader import _unify_schema
from data.preprocessing import load_scaler, scale
from data.schema import CICIOT_COL_MAP, FEATURE_NAMES
from models.lightgbm_model import LightGBMDetector


def load_sample(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
        if not set(FEATURE_NAMES).issubset(frame.columns):
            frame = _unify_schema(frame, CICIOT_COL_MAP)
        return frame[FEATURE_NAMES].iloc[0].to_numpy()
    with path.open() as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        if len(payload) != len(FEATURE_NAMES):
            raise ValueError(f"Expected {len(FEATURE_NAMES)} feature values, got {len(payload)}")
        return np.asarray(payload, dtype=object)
    return pd.DataFrame([payload]).reindex(columns=FEATURE_NAMES).iloc[0].to_numpy()


def predict_with_explanations(raw_features: np.ndarray) -> dict:
    model = LightGBMDetector().load()
    preprocessor = load_scaler()
    scaled = scale(np.asarray(raw_features, dtype=object).reshape(1, -1), preprocessor)[0]
    label, confidence, probabilities = model.predict_single(scaled)
    from xai.shap_explainer import TreeSHAPExplainer
    shap_result = TreeSHAPExplainer(model).explain_local(scaled, label)
    return {
        "predicted_id": label,
        "predicted_class": LABEL_MAP.get(label, str(label)),
        "confidence": confidence,
        "probabilities": probabilities.tolist(),
        "shap": shap_result,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict and explain one network flow")
    parser.add_argument("--sample", required=True, type=Path, help="JSON or one-row CSV")
    args = parser.parse_args()
    print(json.dumps(predict_with_explanations(load_sample(args.sample)), indent=2))


if __name__ == "__main__":
    main()