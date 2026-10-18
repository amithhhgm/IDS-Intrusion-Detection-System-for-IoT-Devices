"""Two-stage CICIoT2023 family/type LightGBM experiment."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import LABEL_MAP, RESULT_DIR  # noqa: E402
from data.loader import load_ciciot2023  # noqa: E402
from data.preprocessing import prepare_lgbm_data, prepare_test_data, split_dataset  # noqa: E402
from models.lightgbm_model import LightGBMDetector  # noqa: E402


FAMILY_MAP = {
    0: "other", 1: "ddos", 2: "ddos", 3: "ddos", 4: "ddos", 5: "ddos", 6: "ddos",
    7: "ddos", 8: "ddos", 9: "ddos", 10: "ddos", 11: "ddos", 12: "ddos",
    13: "dos", 14: "dos", 15: "dos", 16: "dos", 17: "other", 18: "other", 19: "other",
    20: "other", 21: "other", 22: "other", 23: "other", 24: "other", 25: "other",
    26: "other", 27: "other", 28: "other", 29: "other", 30: "other", 31: "other",
    32: "other", 33: "other",
}
FAMILY_IDS = {name: index for index, name in enumerate(["ddos", "dos", "other"])}


def make_model(num_class):
    return LightGBMDetector({
        "objective": "multiclass", "num_class": num_class, "num_leaves": 63,
        "max_depth": 8, "learning_rate": 0.05, "n_estimators": 300,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
        "class_weight": "balanced", "n_jobs": -1, "random_state": 42, "verbose": -1,
    })


def main():
    frame = load_ciciot2023(max_rows_per_file=5000)
    train_df, val_df, test_df = split_dataset(frame)
    X_train, y_train, X_val, y_val, scaler = prepare_lgbm_data(train_df, val_df, apply_smote=False)
    X_test, y_test = prepare_test_data(test_df, scaler)

    coarse_train = np.array([FAMILY_IDS[FAMILY_MAP[int(label)]] for label in y_train])
    coarse_val = np.array([FAMILY_IDS[FAMILY_MAP[int(label)]] for label in y_val])
    coarse = make_model(3).train(X_train, coarse_train, X_val, coarse_val)
    specialists = {}
    for family in ["ddos", "dos", "other"]:
        labels = sorted({label for label, name in FAMILY_MAP.items() if name == family})
        label_to_local = {label: index for index, label in enumerate(labels)}
        train_mask = np.isin(y_train, labels)
        val_mask = np.isin(y_val, labels)
        specialists[family] = (make_model(len(labels)).train(
            X_train[train_mask], np.array([label_to_local[int(label)] for label in y_train[train_mask]]),
            X_val[val_mask], np.array([label_to_local[int(label)] for label in y_val[val_mask]]),
        ), labels)

    coarse_predictions = coarse.predict(X_test)
    final_predictions = np.zeros(len(X_test), dtype=np.int64)
    for family, family_id in FAMILY_IDS.items():
        mask = coarse_predictions == family_id
        if not np.any(mask):
            continue
        specialist, labels = specialists[family]
        local_predictions = specialist.predict(X_test[mask])
        final_predictions[mask] = np.asarray(labels)[local_predictions]

    report = classification_report(
        y_test, final_predictions, labels=list(range(len(LABEL_MAP))),
        target_names=[LABEL_MAP[i] for i in range(len(LABEL_MAP))],
        output_dict=True, zero_division=0,
    )
    weak = ["DDoS-SYN_Flood", "DDoS-SynonymousIP_Flood", "Uploading_Attack",
            "XSS", "Backdoor_Malware", "Recon-OS_Scan"]
    result = {
        "rows": len(frame),
        "macro_f1": float(f1_score(y_test, final_predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, final_predictions, average="weighted", zero_division=0)),
        "baseline_macro_f1": 0.678113038444406,
        "weak_classes": {name: report[name] for name in weak},
        "per_class": report,
    }
    (RESULT_DIR / "hierarchical_ciciot.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"macro_f1": result["macro_f1"], "weighted_f1": result["weighted_f1"], "weak_classes": result["weak_classes"]}, indent=2))


if __name__ == "__main__":
    main()