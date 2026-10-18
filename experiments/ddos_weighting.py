"""Controlled targeted class-weight experiment for CICIoT2023 confusion pairs."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import f1_score, classification_report

from config import LGBM_PARAMS, LABEL_MAP, RESULT_DIR
from data.loader import load_ciciot2023
from data.preprocessing import prepare_lgbm_data, prepare_test_data, split_dataset
from models.lightgbm_model import LightGBMDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    frame = load_ciciot2023(max_rows_per_file=5000)
    train_df, val_df, test_df = split_dataset(frame)
    X_train, y_train, X_val, y_val, preprocessor = prepare_lgbm_data(
        train_df, val_df, apply_smote=False,
    )
    X_test, y_test = prepare_test_data(test_df, preprocessor)

    counts = np.bincount(y_train, minlength=len(LABEL_MAP))
    base_weights = {
        class_id: len(y_train) / (len(LABEL_MAP) * max(int(count), 1))
        for class_id, count in enumerate(counts)
    }
    targeted_classes = [8, 9, 10, 11, 13, 14, 15, 16, 21, 22, 23, 24, 25, 26, 27, 28, 32]
    targeted_weights = base_weights.copy()
    for class_id in targeted_classes:
        targeted_weights[class_id] *= 1.5

    params = LGBM_PARAMS.copy()
    params["class_weight"] = targeted_weights
    model = LightGBMDetector(params=params).train(X_train, y_train, X_val, y_val)
    predictions = model.predict(X_test)
    report = classification_report(
        y_test, predictions, labels=list(range(len(LABEL_MAP))),
        target_names=[LABEL_MAP[i] for i in range(len(LABEL_MAP))],
        output_dict=True, zero_division=0,
    )
    strong_classes = [name for name in LABEL_MAP.values() if report[name]["f1-score"] >= 0.9]
    result = {
        "experiment": "targeted_weak_class_weight_1.5x",
        "targeted_classes": {str(i): LABEL_MAP[i] for i in targeted_classes},
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "strong_class_count_f1_ge_0.9": len(strong_classes),
        "strong_class_mean_f1": float(np.mean([report[name]["f1-score"] for name in strong_classes])) if strong_classes else 0.0,
        "per_class": report,
    }
    path = RESULT_DIR / "ddos_weighting_experiment.json"
    path.write_text(json.dumps(result, indent=2))
    logging.info("Saved %s", path)
    logging.info("Targeted weighting: macro_f1=%.4f weighted_f1=%.4f strong_mean=%.4f",
                 result["macro_f1"], result["weighted_f1"], result["strong_class_mean_f1"])


if __name__ == "__main__":
    main()