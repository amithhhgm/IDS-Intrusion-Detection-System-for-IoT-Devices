"""Leakage-safe CICIoT2023 LightGBM training and XAI pipeline."""

import argparse
import json
import logging
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from config import (
    ARTIFACT_DIR, DEV_MAX_ROWS_PER_FILE, DEV_MODE, LABEL_MAP, LGBM_PARAMS,
    MODEL_DIR, REPORT_DIR, RESULT_DIR, SHAP_SAMPLE_SIZE,
)
from data.loader import load_dataset
from data.preprocessing import prepare_lgbm_data, prepare_test_data, save_scaler, split_dataset
from data.ood import FeatureOODGuard
from data.schema import FEATURE_NAMES
from data.validation import validate_dataset
from models.lightgbm_model import LightGBMDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("logs/train.log")],
)
logger = logging.getLogger("train")


def parse_args():
    parser = argparse.ArgumentParser(description="Train CICIoT2023 LightGBM IDS")
    parser.add_argument("--dataset", default="ciciot2023")
    parser.add_argument("--full", action="store_true", help="Read all rows per CSV")
    parser.add_argument("--max-rows-per-file", type=int, default=None)
    parser.add_argument("--smote", action="store_true", help="Apply SMOTE-ENN to training data")
    parser.add_argument("--shap-sample-size", type=int, default=SHAP_SAMPLE_SIZE)
    parser.add_argument("--skip-xai", action="store_true")
    return parser.parse_args()


def save_schema(preprocessor, class_ids):
    schema = {
        "model_version": "ciciot2023-lightgbm-v1",
        "feature_names": FEATURE_NAMES,
        "feature_order": list(FEATURE_NAMES),
        "class_ids": {str(int(i)): LABEL_MAP[int(i)] for i in class_ids},
        "preprocessing": {
            "numeric_conversion": "pandas.to_numeric(errors='coerce')",
            "infinity_policy": "replace +/-inf with NaN",
            "imputation": "median fitted on training split only",
            "scaling": "MinMaxScaler fitted on training split only",
            "invalid_training_values": preprocessor.invalid_counts,
            "constant_features": preprocessor.constant_features,
        },
    }
    with (ARTIFACT_DIR / "feature_schema.json").open("w") as handle:
        json.dump(schema, handle, indent=2)
    with (ARTIFACT_DIR / "label_mapping.json").open("w") as handle:
        json.dump(schema["class_ids"], handle, indent=2)


def save_confusion_matrix(y_true, y_pred):
    labels = sorted(set(y_true) | set(y_pred))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    names = [LABEL_MAP.get(int(label), str(label)) for label in labels]
    ax.set_xticks(range(len(labels)), names, rotation=75, ha="right")
    ax.set_yticks(range(len(labels)), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("CICIoT2023 LightGBM confusion matrix")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def save_confusion_pairs(y_true, y_pred):
    """Save the most common directed class confusions for diagnosis."""
    labels = sorted(set(y_true) | set(y_pred))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    pairs = []
    for row_index, true_label in enumerate(labels):
        for column_index, predicted_label in enumerate(labels):
            if true_label != predicted_label and matrix[row_index, column_index] > 0:
                pairs.append({
                    "true_class_id": int(true_label),
                    "true_class": LABEL_MAP.get(int(true_label), str(true_label)),
                    "predicted_class_id": int(predicted_label),
                    "predicted_class": LABEL_MAP.get(int(predicted_label), str(predicted_label)),
                    "count": int(matrix[row_index, column_index]),
                })
    pairs.sort(key=lambda item: item["count"], reverse=True)
    with (RESULT_DIR / "confusion_pairs.json").open("w") as handle:
        json.dump(pairs, handle, indent=2)
    with (REPORT_DIR / "confusion_pairs.txt").open("w") as handle:
        handle.write("True class -> predicted class | count\n")
        for pair in pairs[:30]:
            handle.write(
                f"{pair['true_class']} -> {pair['predicted_class']} | {pair['count']}\n"
            )


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    labels = sorted(set(y_test) | set(y_pred))
    target_names = [LABEL_MAP.get(int(label), str(label)) for label in labels]
    report = classification_report(
        y_test, y_pred, labels=labels, target_names=target_names,
        zero_division=0, output_dict=True,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "per_class": report,
        "n_test_samples": int(len(y_test)),
    }
    try:
        metrics["roc_auc_ovr_macro"] = float(
            roc_auc_score(y_test, y_proba, labels=list(range(y_proba.shape[1])),
                          multi_class="ovr", average="macro")
        )
    except ValueError as exc:
        logger.warning("Multiclass ROC-AUC unavailable: %s", exc)
    with (RESULT_DIR / "metrics.json").open("w") as handle:
        json.dump(metrics, handle, indent=2)
    with (REPORT_DIR / "classification_report.txt").open("w") as handle:
        handle.write(classification_report(
            y_test, y_pred, labels=labels, target_names=target_names, zero_division=0,
        ))
    save_confusion_matrix(y_test, y_pred)
    save_confusion_pairs(y_test, y_pred)
    logger.info("Test metrics: accuracy=%.4f macro_f1=%.4f weighted_f1=%.4f",
                metrics["accuracy"], metrics["macro_f1"], metrics["weighted_f1"])
    return metrics, y_pred


def generate_xai(model, X_train, X_test, shap_sample_size):
    import shap
    from xai.lime_explainer import LIMEExplainer
    from xai.shap_explainer import TreeSHAPExplainer

    sample = X_test[:min(shap_sample_size, len(X_test))]
    shap_explainer = TreeSHAPExplainer(model)
    importance = shap_explainer.compute_global_importance(sample, save=True)
    REPORT_DIR.joinpath("shap").mkdir(parents=True, exist_ok=True)
    importance.to_csv(REPORT_DIR / "shap" / "global_feature_importance.csv", index=False)
    shap_values = shap_explainer.explain_batch(sample)
    shap.summary_plot(shap_values[0], sample, feature_names=FEATURE_NAMES, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "shap" / "summary_class_0.png", dpi=150, bbox_inches="tight")
    plt.close()
    fig, ax = plt.subplots(figsize=(10, 7))
    top = importance.head(20).sort_values("importance_mean")
    ax.barh(top["feature"], top["importance_mean"], color="#1f77b4")
    ax.set_title("Global SHAP feature importance")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "shap" / "bar.png", dpi=150)
    plt.close(fig)

    local = shap_explainer.explain_local(sample[0], int(model.predict(sample[:1])[0]))
    with (REPORT_DIR / "shap" / "local_explanation.json").open("w") as handle:
        json.dump(local, handle, indent=2)

    lime_explainer = LIMEExplainer(X_train)
    label, confidence, _ = model.predict_single(sample[0])
    lime = lime_explainer.explain_local(sample[0], model.predict_proba, label)
    REPORT_DIR.joinpath("lime").mkdir(parents=True, exist_ok=True)
    with (REPORT_DIR / "lime" / "local_explanation.json").open("w") as handle:
        json.dump({"predicted_class": LABEL_MAP[label], "confidence": confidence, **lime}, handle, indent=2)
    logger.info("Generated bounded SHAP and LIME explanations for %s sample(s)", len(sample))
    return {"shap_top_features": importance.head(10)["feature"].tolist(), "lime": lime}


def main():
    args = parse_args()
    started = time.time()
    max_rows = args.max_rows_per_file
    if max_rows is None and not args.full:
        max_rows = DEV_MAX_ROWS_PER_FILE if DEV_MODE else None
    logger.info("[1/8] Loading dataset (max_rows_per_file=%s)", max_rows)
    df = load_dataset(args.dataset, max_rows_per_file=max_rows)
    logger.info("[2/8] Validating dataset")
    validation = validate_dataset(df)
    logger.info("[3/8] Cleaning data through the fitted preprocessing boundary")
    df_train, df_val, df_test = split_dataset(df)
    logger.info("[4/8] Splitting dataset: train=%s val=%s test=%s", len(df_train), len(df_val), len(df_test))
    logger.info("[5/8] Fitting preprocessing on training data only")
    X_train, y_train, X_val, y_val, preprocessor = prepare_lgbm_data(
        df_train, df_val, apply_smote=args.smote,
    )
    assert np.isfinite(X_train).all() and np.isfinite(X_val).all()
    logger.info("[6/8] Training LightGBM")
    params = LGBM_PARAMS.copy()
    params["num_class"] = len(validation["class_distribution"])
    model = LightGBMDetector(params=params)
    model.train(X_train, y_train, X_val, y_val)
    save_scaler(preprocessor)
    model.save()
    model.save_lgb_format()
    ood_guard = FeatureOODGuard.fit(df_train[FEATURE_NAMES].to_numpy())
    ood_guard.save()
    from dashboard.artifact_integrity import write_artifact_manifest

    write_artifact_manifest()
    logger.info("Saved live OOD reference from the unresampled training split")
    save_schema(preprocessor, sorted(validation["class_distribution"], key=int))
    logger.info("[7/8] Evaluating held-out test data")
    X_test, y_test = prepare_test_data(df_test, preprocessor)
    metrics, _ = evaluate(model, X_test, y_test)
    xai = {}
    if not args.skip_xai:
        logger.info("[8/8] Generating bounded SHAP/LIME outputs")
        try:
            xai = generate_xai(model, X_train, X_test, args.shap_sample_size)
        except Exception as exc:
            logger.exception("XAI generation failed: %s", exc)
            xai = {"error": str(exc)}
    else:
        logger.info("[8/8] XAI generation skipped")
    result = {
        "dataset_shape": [int(df.shape[0]), int(df.shape[1])],
        "classes": validation["class_distribution"],
        "split_sizes": {"train": len(df_train), "validation": len(df_val), "test": len(df_test)},
        "metrics": metrics,
        "xai": xai,
        "reproducibility": {"python": sys.version, "platform": platform.platform()},
        "elapsed_seconds": round(time.time() - started, 2),
    }
    with (RESULT_DIR / "training_results.json").open("w") as handle:
        json.dump(result, handle, indent=2, default=str)
    logger.info("Training complete in %.1fs", time.time() - started)
    return result


if __name__ == "__main__":
    main()