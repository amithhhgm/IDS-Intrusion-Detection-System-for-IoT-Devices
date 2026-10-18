"""Train and explain a Random Forest on the available ToN-IoT subset."""

import argparse
import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from config import LABEL_MAP, MODEL_DIR, REPORT_DIR, RESULT_DIR
from data.loader import load_dataset
from data.preprocessing import prepare_lgbm_data, prepare_test_data, split_dataset, save_scaler
from data.schema import FEATURE_NAMES
from models.random_forest import RandomForestDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("random_forest")


def main():
    parser = argparse.ArgumentParser(description="Train Random Forest on ToN-IoT")
    parser.add_argument("--dataset", default="ton_iot")
    parser.add_argument("--target", choices=["label", "type"], default="label")
    parser.add_argument("--network-only", action="store_true")
    parser.add_argument("--shap-sample-size", type=int, default=500)
    parser.add_argument("--lime-samples", type=int, default=200)
    args = parser.parse_args()

    frame = load_dataset(
        args.dataset,
        target_column=args.target,
        network_only=args.network_only or args.target == "type",
    )
    train_df, val_df, test_df = split_dataset(frame)
    X_train, y_train, X_val, y_val, preprocessor = prepare_lgbm_data(
        train_df, val_df, apply_smote=False,
    )
    X_test, y_test = prepare_test_data(test_df, preprocessor)
    assert np.isfinite(X_train).all() and np.isfinite(X_test).all()

    artifact_suffix = "multiclass" if args.target == "type" else "binary"
    model = RandomForestDetector().train(X_train, y_train)
    model.save(MODEL_DIR / f"random_forest_ton_iot_{artifact_suffix}.pkl")
    save_scaler(preprocessor, MODEL_DIR / f"random_forest_ton_iot_{artifact_suffix}_scaler.pkl")

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    class_ids = sorted(set(y_test) | set(predictions))
    type_names = ["normal", "backdoor", "ddos", "dos", "injection", "mitm",
                  "password", "ransomware", "scanning", "xss"]
    names = [type_names[int(class_id)] if args.target == "type" else str(int(class_id))
             for class_id in class_ids]
    informative_features = [
        FEATURE_NAMES[index] for index, (minimum, maximum) in enumerate(
            zip(np.min(X_train, axis=0), np.max(X_train, axis=0))
        ) if minimum != maximum
    ]
    majority_baseline = float(np.max(np.bincount(y_test)) / len(y_test))
    metrics = {
        "dataset": args.dataset,
        "rows": int(len(frame)),
        "features": len(FEATURE_NAMES),
        "classes": {str(int(label)): int(count) for label, count in frame["label"].value_counts().sort_index().items()},
        "split_sizes": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "majority_class_accuracy_baseline": majority_baseline,
        "informative_features": informative_features,
        "informative_feature_count": len(informative_features),
        "per_class": classification_report(y_test, predictions, labels=class_ids,
                                             target_names=names, output_dict=True, zero_division=0),
        "probability_rows_sum_to_one": bool(np.allclose(probabilities.sum(axis=1), 1.0)),
    }
    result_stem = f"random_forest_ton_iot_{artifact_suffix}"
    RESULT_DIR.joinpath(f"{result_stem}_metrics.json").write_text(json.dumps(metrics, indent=2))
    REPORT_DIR.joinpath(f"{result_stem}_classification_report.txt").write_text(
        classification_report(y_test, predictions, labels=class_ids, target_names=names, zero_division=0)
    )

    cm = confusion_matrix(y_test, predictions, labels=class_ids)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_ids)), names)
    ax.set_yticks(range(len(class_ids)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("ToN-IoT Random Forest confusion matrix")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / f"{result_stem}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    sample = X_test[:min(args.shap_sample_size, len(X_test))]
    explainer = shap.TreeExplainer(model.model)
    shap_values = explainer.shap_values(sample)
    if isinstance(shap_values, list):
        values_by_class = shap_values
    elif shap_values.ndim == 3:
        values_by_class = [shap_values[:, :, index] for index in range(shap_values.shape[2])]
    else:
        values_by_class = [shap_values]
    global_values = np.mean([np.abs(values) for values in values_by_class], axis=(0, 1))
    importance = sorted(zip(FEATURE_NAMES, global_values), key=lambda item: item[1], reverse=True)
    REPORT_DIR.joinpath("shap").mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "shap" / f"{result_stem}_global.json").write_text(
        json.dumps([{"feature": name, "importance": float(value)} for name, value in importance], indent=2)
    )
    local_values = values_by_class[int(model.predict(sample[:1])[0])][0]
    local_indices = np.argsort(np.abs(local_values))[::-1][:5]
    local = {
        "predicted_class": int(model.predict(sample[:1])[0]),
        "confidence": float(np.max(model.predict_proba(sample[:1])[0])),
        "top_features": [
            {"name": FEATURE_NAMES[index], "shap_value": float(local_values[index]),
             "feature_value": float(sample[0, index])}
            for index in local_indices
        ],
    }
    (REPORT_DIR / "shap" / f"{result_stem}_local.json").write_text(json.dumps(local, indent=2))

    from xai.lime_explainer import LIMEExplainer
    lime = LIMEExplainer(
        X_train[:min(len(X_train), 100000)],
        class_names=[name.title() for name in names],
    )
    label = int(model.predict(sample[:1])[0])
    lime_result = lime.explain_local(sample[0], model.predict_proba, label,
                                     num_samples=args.lime_samples)
    REPORT_DIR.joinpath("lime").mkdir(parents=True, exist_ok=True)
    lime_result["predicted_class"] = names[class_ids.index(label)]
    (REPORT_DIR / "lime" / f"{result_stem}_local.json").write_text(json.dumps(lime_result, indent=2))
    logger.info("Random Forest ToN-IoT results: accuracy=%.4f macro_f1=%.4f",
                metrics["accuracy"], metrics["macro_f1"])


if __name__ == "__main__":
    main()