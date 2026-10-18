"""Predict and optionally explain one row with a saved ToN-IoT Random Forest."""

import argparse
import json

import numpy as np

from config import MODEL_DIR
from data.loader import load_ton_iot
from data.preprocessing import load_scaler, prepare_test_data
from models.random_forest import RandomForestDetector

TYPE_NAMES = [
    "normal", "backdoor", "ddos", "dos", "injection",
    "mitm", "password", "ransomware", "scanning", "xss",
]


def main():
    parser = argparse.ArgumentParser(description="Predict one ToN-IoT row with Random Forest")
    parser.add_argument("--target", choices=["label", "type"], default="type")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()

    suffix = "multiclass" if args.target == "type" else "binary"
    frame = load_ton_iot(
        target_column=args.target,
        network_only=args.target == "type",
    )
    if not 0 <= args.sample_index < len(frame):
        raise ValueError(f"sample-index must be between 0 and {len(frame) - 1}")

    scaler = load_scaler(MODEL_DIR / f"random_forest_ton_iot_{suffix}_scaler.pkl")
    model = RandomForestDetector().load(MODEL_DIR / f"random_forest_ton_iot_{suffix}.pkl")
    features, _ = prepare_test_data(frame.iloc[[args.sample_index]], scaler)
    probabilities = model.predict_proba(features)[0]
    class_id = int(model.predict(features)[0])
    names = TYPE_NAMES if args.target == "type" else ["Normal", "Attack"]
    result = {
        "target": args.target,
        "sample_index": args.sample_index,
        "predicted_id": class_id,
        "predicted_class": names[class_id],
        "confidence": float(probabilities[class_id]),
        "probabilities": probabilities.tolist(),
    }

    if args.explain:
        import shap
        from xai.lime_explainer import LIMEExplainer

        shap_values = shap.TreeExplainer(model.model).shap_values(features)
        if isinstance(shap_values, list):
            values = shap_values[class_id][0]
        elif shap_values.ndim == 3:
            values = shap_values[0, :, class_id]
        else:
            values = shap_values[0]
        top_indices = np.argsort(np.abs(values))[::-1][:5]
        result["shap_top_features"] = [
            {"feature_index": int(index), "shap_value": float(values[index]),
             "feature_value": float(features[0, index])}
            for index in top_indices
        ]
        background, _ = prepare_test_data(frame.iloc[:min(100000, len(frame))], scaler)
        lime = LIMEExplainer(
            background,
            class_names=[name.title() for name in names],
        )
        result["lime"] = lime.explain_local(
            features[0], model.predict_proba, class_id, num_samples=200,
        )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()