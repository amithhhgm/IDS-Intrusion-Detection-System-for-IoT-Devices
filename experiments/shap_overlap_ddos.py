"""Compare SHAP distributions for the main CICIoT2023 confusion pairs."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import LABEL_MAP, MODEL_DIR, RESULT_DIR  # noqa: E402
from data.loader import load_ciciot2023  # noqa: E402
from data.preprocessing import load_scaler, prepare_test_data  # noqa: E402
from data.schema import FEATURE_NAMES  # noqa: E402
from models.lightgbm_model import LightGBMDetector  # noqa: E402


PAIRS = [(10, 15), (8, 9), (8, 14), (11, 16)]


def js_divergence(left, right, bins=20):
    values = np.concatenate([left, right])
    if np.allclose(values.min(), values.max()):
        return 0.0
    edges = np.linspace(values.min(), values.max(), bins + 1)
    p = np.histogram(left, bins=edges, density=False)[0].astype(float)
    q = np.histogram(right, bins=edges, density=False)[0].astype(float)
    p /= max(p.sum(), 1.0)
    q /= max(q.sum(), 1.0)
    midpoint = (p + q) / 2.0
    p_terms = np.zeros_like(p)
    q_terms = np.zeros_like(q)
    p_mask = p > 0
    q_mask = q > 0
    p_terms[p_mask] = p[p_mask] * np.log2(p[p_mask] / midpoint[p_mask])
    q_terms[q_mask] = q[q_mask] * np.log2(q[q_mask] / midpoint[q_mask])
    return float(0.5 * (p_terms.sum() + q_terms.sum()))


def main():
    model = LightGBMDetector().load()
    scaler = load_scaler()
    frame = load_ciciot2023(max_rows_per_file=5000)
    global_importance = pd.read_csv(MODEL_DIR / "global_shap_importance.csv")
    top_features = global_importance.head(15)["feature"].tolist()
    top_indices = [FEATURE_NAMES.index(feature) for feature in top_features]

    X, _ = prepare_test_data(frame, scaler)
    explainer = shap.TreeExplainer(model.booster)
    output = {"top_features": top_features, "pairs": {}}
    heatmap = []
    for left, right in PAIRS:
        left_indices = np.flatnonzero(frame["label"].to_numpy() == left)[:500]
        right_indices = np.flatnonzero(frame["label"].to_numpy() == right)[:500]
        left_shap = explainer.shap_values(X[left_indices])
        right_shap = explainer.shap_values(X[right_indices])
        if isinstance(left_shap, list):
            left_values = left_shap[left][:, top_indices]
            right_values = right_shap[right][:, top_indices]
        else:
            left_values = left_shap[:, top_indices, left]
            right_values = right_shap[:, top_indices, right]

        pair_metrics = {}
        row = []
        for column, feature in enumerate(top_features):
            left_feature = left_values[:, column]
            right_feature = right_values[:, column]
            pooled = np.sqrt((np.var(left_feature) + np.var(right_feature)) / 2.0)
            effect = float(abs(np.mean(left_feature) - np.mean(right_feature)) / pooled) if pooled else 0.0
            divergence = js_divergence(left_feature, right_feature)
            pair_metrics[feature] = {
                "js_divergence": divergence,
                "standardized_mean_difference": effect,
                "left_mean": float(np.mean(left_feature)),
                "right_mean": float(np.mean(right_feature)),
            }
            row.append(divergence)
        output["pairs"][f"{left}_vs_{right}"] = {
            "left_class": LABEL_MAP[left], "right_class": LABEL_MAP[right],
            "left_samples": len(left_indices), "right_samples": len(right_indices),
            "features": pair_metrics,
            "most_separating_features": sorted(
                pair_metrics, key=lambda name: pair_metrics[name]["js_divergence"], reverse=True
            )[:5],
            "near_identical_features": sorted(
                pair_metrics, key=lambda name: pair_metrics[name]["js_divergence"]
            )[:5],
        }
        heatmap.append(row)

    output_path = RESULT_DIR / "shap_overlap_ddos.json"
    output_path.write_text(json.dumps(output, indent=2))
    fig, ax = plt.subplots(figsize=(15, 5))
    image = ax.imshow(heatmap, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(top_features)), top_features, rotation=75, ha="right")
    ax.set_yticks(range(len(PAIRS)), [f"{LABEL_MAP[a]} vs {LABEL_MAP[b]}" for a, b in PAIRS])
    ax.set_title("SHAP Jensen-Shannon divergence for confused CICIoT2023 pairs")
    fig.colorbar(image, ax=ax, label="JS divergence")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "shap_overlap_ddos.png", dpi=180)
    plt.close(fig)
    print(f"Saved {output_path} and results/shap_overlap_ddos.png")


if __name__ == "__main__":
    main()