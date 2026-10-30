"""Train a LightGBM model from parquet files recorded by record_live_flows.py."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import LGBM_PARAMS, MODEL_DIR  # noqa: E402
from data.ood import FeatureOODGuard  # noqa: E402
from data.preprocessing import fit_scaler, scale, save_scaler  # noqa: E402
from data.schema import FEATURE_NAMES  # noqa: E402
from models.lightgbm_model import LightGBMDetector  # noqa: E402


def load_live_flows(data_dir: Path) -> pd.DataFrame:
    paths = sorted(data_dir.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No parquet flows found in {data_dir}")
    frames = [pd.read_parquet(path) for path in paths]
    frame = pd.concat(frames, ignore_index=True)
    missing = [name for name in FEATURE_NAMES + ["label"] if name not in frame]
    if missing:
        raise ValueError(f"Live flow files are missing columns: {', '.join(missing)}")
    frame[FEATURE_NAMES] = frame[FEATURE_NAMES].apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(subset=["label"])
    if frame["label"].nunique() < 2:
        raise ValueError("At least two live-flow classes are required")
    counts = frame["label"].value_counts()
    if (counts < 2).any():
        raise ValueError("Every live-flow class needs at least two rows for a stratified split")
    return frame


def train_live_model(
    data_dir: Path,
    model_dir: Path = MODEL_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    frame = load_live_flows(data_dir)
    class_names = sorted(str(value) for value in frame["label"].unique())
    class_to_id = {name: index for index, name in enumerate(class_names)}
    y = frame["label"].map(lambda value: class_to_id[str(value)]).to_numpy(dtype=np.int64)
    X = frame[FEATURE_NAMES].to_numpy(dtype=np.float64)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    scaler = fit_scaler(X_train)
    X_train_scaled = scale(X_train, scaler)
    X_test_scaled = scale(X_test, scaler)
    params = LGBM_PARAMS.copy()
    params["num_class"] = len(class_names)
    model = LightGBMDetector(params=params)
    model.train(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "live_lightgbm_model.pkl"
    scaler_path = model_dir / "live_scaler.pkl"
    ood_path = model_dir / "live_ood_reference.pkl"
    model.save(model_path)
    save_scaler(scaler, scaler_path)
    FeatureOODGuard.fit(X_train).save(ood_path)
    (model_dir / "live_label_mapping.json").write_text(
        json.dumps({str(index): name for name, index in class_to_id.items()}, indent=2) + "\n",
        encoding="utf-8",
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    matrix = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))
    print("Per-class precision/recall/F1:")
    print(classification_report(
        y_test, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, zero_division=0,
    ))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(matrix)
    return {
        "model_path": model_path,
        "scaler_path": scaler_path,
        "ood_path": ood_path,
        "class_names": class_names,
        "report": report,
        "confusion_matrix": matrix.tolist(),
        "rows": len(frame),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "live_flows")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    result = train_live_model(args.data_dir, args.model_dir)
    print(f"Saved live model artifacts in {result['model_path'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
