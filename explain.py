"""Generate bounded SHAP/LIME reports from the currently saved model."""

import argparse
import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from config import LABEL_MAP, MODEL_DIR, REPORT_DIR
from data.loader import load_dataset
from data.preprocessing import load_scaler
from data.schema import FEATURE_NAMES
from data.preprocessing import split_dataset
from models.lightgbm_model import LightGBMDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    parser = argparse.ArgumentParser(description="Explain the saved IDS model")
    parser.add_argument("--dataset", default="ciciot2023")
    parser.add_argument("--max-rows-per-file", type=int, default=5000)
    parser.add_argument("--shap-sample-size", type=int, default=1000)
    args = parser.parse_args()

    model = LightGBMDetector().load()
    preprocessor = load_scaler()
    df = load_dataset(args.dataset, max_rows_per_file=args.max_rows_per_file)
    train_df, _, test_df = split_dataset(df)
    X_train = preprocessor.transform(train_df[FEATURE_NAMES].values)
    X_test = preprocessor.transform(test_df[FEATURE_NAMES].values)
    sample = X_test[:min(args.shap_sample_size, len(X_test))]

    from xai.shap_explainer import TreeSHAPExplainer
    from xai.lime_explainer import LIMEExplainer

    shap_exp = TreeSHAPExplainer(model)
    importance = shap_exp.compute_global_importance(sample, save=True)
    REPORT_DIR.joinpath("shap").mkdir(parents=True, exist_ok=True)
    importance.to_csv(REPORT_DIR / "shap" / "global_feature_importance.csv", index=False)
    shap_values = shap_exp.explain_batch(sample)
    shap.summary_plot(shap_values[0], sample, feature_names=FEATURE_NAMES, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "shap" / "summary_class_0.png", dpi=150, bbox_inches="tight")
    plt.close()
    local_label = int(model.predict(sample[:1])[0])
    local = shap_exp.explain_local(sample[0], local_label)
    with (REPORT_DIR / "shap" / "local_explanation.json").open("w") as handle:
        json.dump(local, handle, indent=2)

    lime = LIMEExplainer(X_train[:min(100000, len(X_train))])
    label, confidence, _ = model.predict_single(sample[0])
    lime_result = lime.explain_local(sample[0], model.predict_proba, label)
    REPORT_DIR.joinpath("lime").mkdir(parents=True, exist_ok=True)
    with (REPORT_DIR / "lime" / "local_explanation.json").open("w") as handle:
        json.dump({"predicted_class": LABEL_MAP[label], "confidence": confidence, **lime_result}, handle, indent=2)
    print(json.dumps({"rows": len(df), "shap_sample": len(sample), "local_class": LABEL_MAP[label]}, indent=2))


if __name__ == "__main__":
    main()