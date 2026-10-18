"""Binary cross-dataset transfer evaluation using the unified 78-feature schema."""

import json
import logging
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import LABEL_COL, RESULT_DIR  # noqa: E402
from data.loader import load_dataset  # noqa: E402
from data.preprocessing import fit_scaler, scale  # noqa: E402
from data.schema import FEATURE_NAMES  # noqa: E402
from models.random_forest import RandomForestDetector  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("cross_dataset_transfer")


def load_frames():
    return {
        "ciciot2023": load_dataset("ciciot2023", max_rows_per_file=100),
        "ton_iot": load_dataset("ton_iot", target_column=LABEL_COL),
        "nsl_kdd": load_dataset("nsl_kdd"),
    }


def binary_target(frame):
    return (frame[LABEL_COL].to_numpy(dtype=np.int64) > 0).astype(np.int64)


def main():
    frames = load_frames()
    results = {"target_definition": "label > 0 means attack", "datasets": {}}
    for source_name, source_frame in frames.items():
        source_X = source_frame[FEATURE_NAMES].values
        source_y = binary_target(source_frame)
        train_indices, _ = train_test_split(
            np.arange(len(source_y)), test_size=0.2, stratify=source_y, random_state=42,
        )
        scaler = fit_scaler(source_X[train_indices])
        X_source = scale(source_X[train_indices], scaler)
        y_source = source_y[train_indices]
        model = RandomForestDetector(n_estimators=75).train(X_source, y_source)
        source_result = {"train_rows": len(train_indices), "evaluations": {}}
        for target_name, target_frame in frames.items():
            target_X = scale(target_frame[FEATURE_NAMES].values, scaler)
            target_y = binary_target(target_frame)
            predictions = model.predict(target_X)
            source_result["evaluations"][target_name] = {
                "rows": len(target_y),
                "accuracy": float(accuracy_score(target_y, predictions)),
                "macro_f1": float(f1_score(target_y, predictions, average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(target_y, predictions, average="weighted", zero_division=0)),
            }
        results["datasets"][source_name] = source_result
        logger.info("Source %s complete: %s", source_name, source_result["evaluations"])
    path = RESULT_DIR / "cross_dataset_transfer.json"
    path.write_text(json.dumps(results, indent=2))
    logger.info("Saved %s", path)


if __name__ == "__main__":
    main()