"""
XAI-IDS: Evaluation Script
Generates Tables III-VIII metrics, confusion matrix, PR curves, ablation studies.

Usage:
    python evaluate.py --model lightgbm --dataset all
    python evaluate.py --ablation
    python evaluate.py --window
"""

import argparse
import json
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve, average_precision_score,
    f1_score, precision_score, recall_score
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("evaluate")

from config import MODEL_DIR, RESULT_DIR, LABEL_MAP, N_CLASSES
from data.loader import load_dataset
from data.preprocessing import prepare_test_data, load_scaler, split_dataset
from models.lightgbm_model import LightGBMDetector


def compute_fpr(y_true: np.ndarray, y_pred: np.ndarray, labels=None) -> float:
    """Global False Positive Rate across all classes."""
    labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fp = cm.sum(axis=0) - np.diag(cm)
    tn = cm.sum() - (cm.sum(axis=1) + cm.sum(axis=0) - np.diag(cm))
    fpr = fp / (fp + tn + 1e-10)
    return float(fpr.mean())


def evaluate_model(model, X: np.ndarray, y: np.ndarray, name: str):
    """Full evaluation: F1, Precision, Recall, FPR, per-class report."""
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)
    labels = list(getattr(model.model, "classes_", sorted(set(y) | set(y_pred))))

    metrics = {
        "dataset":    name,
        "macro_f1":   round(f1_score(y, y_pred, average="macro", zero_division=0), 4),
        "macro_prec": round(precision_score(y, y_pred, average="macro", zero_division=0), 4),
        "macro_rec":  round(recall_score(y, y_pred, average="macro", zero_division=0), 4),
        "fpr":        round(compute_fpr(y, y_pred, labels=labels), 4),
        "n_samples":  len(y),
    }

    report = classification_report(
        y, y_pred, labels=labels,
        target_names=[LABEL_MAP.get(int(i), str(i)) for i in labels],
        zero_division=0, output_dict=True
    )
    metrics["per_class"] = report

    logger.info(
        f"\n{'='*55}\n{name}\n"
        f"  Macro F1:    {metrics['macro_f1']:.4f}\n"
        f"  Macro Prec:  {metrics['macro_prec']:.4f}\n"
        f"  Macro Rec:   {metrics['macro_rec']:.4f}\n"
        f"  FPR:         {metrics['fpr']:.4f} ({metrics['fpr']*100:.2f}%)\n"
        f"{'='*55}"
    )
    return metrics, y_pred, y_proba


def plot_confusion_matrix(y_true, y_pred, title: str, save_path: Path):
    """Confusion matrix heatmap (Fig. 7 style)."""
    labels_present = sorted(list(set(y_true) | set(y_pred)))
    label_names = [LABEL_MAP.get(i, str(i)) for i in labels_present]

    cm = confusion_matrix(y_true, y_pred, labels=labels_present)
    cm_norm = cm.astype(float)
    for i in range(len(cm)):
        row_sum = cm[i].sum()
        if row_sum > 0:
            cm_norm[i] = cm[i] / row_sum * 100

    n = max(1, len(labels_present))
    fig, ax = plt.subplots(figsize=(max(10, n * 1.1), max(8, n * 0.95)))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    plt.colorbar(im, ax=ax, fraction=0.046, label="Prediction rate (%)")

    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(label_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(label_names, fontsize=8)
    ax.set_xlabel("Predicted class", fontsize=11, fontweight="bold")
    ax.set_ylabel("True class", fontsize=11, fontweight="bold")

    for i in range(n):
        for j in range(n):
            v = cm_norm[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=7,
                    color="white" if v > 50 else "#2C2C2C",
                    fontweight="bold" if i == j else "normal")

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Confusion matrix saved to {save_path}")


def plot_pr_curves(results_list, save_path: Path):
    """Precision-Recall curves (binary: normal vs attack)."""
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#1A56A0", "#0D2B55", "#0F7B6C", "#1D9E75", "#BA7517", "#7F77DD"]

    for i, (name, y_true, y_proba, _) in enumerate(results_list):
        y_bin = (y_true > 0).astype(int)
        prob_attack = 1.0 - y_proba[:, 0] if y_proba.ndim > 1 else y_proba

        prec, rec, _ = precision_recall_curve(y_bin, prob_attack)
        ap = average_precision_score(y_bin, prob_attack)
        col = colors[i % len(colors)]
        ax.plot(rec, prec, color=col, lw=1.8, label=f"{name} (AUC={ap:.4f})")

    ax.set_xlabel("Recall", fontsize=11, fontweight="bold")
    ax.set_ylabel("Precision", fontsize=11, fontweight="bold")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.3)
    ax.set_title("Precision-Recall Curves — XAI-IDS Models", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"PR curves saved to {save_path}")


def ablation_study(scaler, df_train, df_val, df_test):
    """Table V: ablation — contribution of each component."""
    from data.preprocessing import prepare_lgbm_data

    results = {}
    configs = [("Full XAI-IDS", True), ("w/o SMOTE-ENN", False)]

    for name, use_smote in configs:
        X_tr, y_tr, X_va, y_va, sc = prepare_lgbm_data(df_train, df_val, apply_smote=use_smote)
        m = LightGBMDetector()
        m.train(X_tr, y_tr, X_va, y_va)
        X_te_sc, y_te = prepare_test_data(df_test, sc)

        preds = m.predict(X_te_sc)
        macro_f1 = f1_score(y_te, preds, average="macro", zero_division=0)
        normal_f1 = f1_score(y_te, preds, labels=[0], average="macro", zero_division=0)
        fpr = compute_fpr(y_te, preds)

        results[name] = {"macro_f1": round(float(macro_f1), 4),
                          "normal_f1": round(float(normal_f1), 4),
                          "fpr": round(float(fpr), 4)}
        logger.info(f"Ablation [{name}]: F1={macro_f1:.4f}, Normal-F1={normal_f1:.4f}, FPR={fpr:.4f}")

    return results


def window_ablation(scaler, df_train, df_val, df_test):
    """Table VII: window size ablation for CNN-LSTM."""
    from data.preprocessing import prepare_cnn_lstm_data, prepare_test_windows
    from models.cnn_lstm import CNNLSTM, CNNLSTMTrainer

    results = {}
    for W in [5, 10, 20]:
        try:
            X_tr, y_tr, X_va, y_va = prepare_cnn_lstm_data(df_train, df_val, scaler, window_size=W, apply_smote=True)
            model = CNNLSTM(n_features=78, window_size=W)
            trainer = CNNLSTMTrainer(model)
            trainer.train(X_tr, y_tr, X_va, y_va, epochs=5)

            X_te, y_te = prepare_test_windows(df_test, scaler, window_size=W)
            y_pred = trainer.predict(X_te)
            f1 = f1_score(y_te, y_pred, average="macro", zero_division=0)
            results[f"W={W}"] = {"macro_f1": round(float(f1), 4)}
            logger.info(f"Window W={W}: F1={f1:.4f}")
        except Exception as e:
            logger.warning(f"Window W={W} failed: {e}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="lightgbm", choices=["lightgbm", "cnn_lstm"])
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--window", action="store_true")
    args = parser.parse_args()

    all_results = {}

    lgbm = LightGBMDetector()
    lgbm.load()
    scaler = load_scaler()

    ds_names = ["ciciot2023", "ton_iot", "nsl_kdd"] if args.dataset == "all" else [args.dataset]
    pr_data = []

    for ds_name in ds_names:
        try:
            df = load_dataset(ds_name)
            X, y = prepare_test_data(df, scaler)
            metrics, y_pred, y_proba = evaluate_model(lgbm, X, y, ds_name)
            all_results[f"lgbm_{ds_name}"] = metrics
            pr_data.append((f"LightGBM-{ds_name}", y, y_proba, metrics["macro_f1"]))

            if ds_name == "ciciot2023":
                plot_confusion_matrix(y, y_pred, f"Confusion Matrix — LightGBM on {ds_name.upper()}",
                                       RESULT_DIR / f"confusion_matrix_{ds_name}.png")
        except FileNotFoundError as e:
            logger.warning(str(e))

    if pr_data:
        plot_pr_curves(pr_data, RESULT_DIR / "pr_curves.png")

    if args.ablation:
        logger.info("\n-- Running Ablation Study --")
        df_tr = load_dataset("ciciot2023")
        df_train, df_val, df_test = split_dataset(df_tr)
        ablation = ablation_study(scaler, df_train, df_val, df_test)
        all_results["ablation"] = ablation
        print("\nTable V — Ablation Study:")
        print(f"{'Config':<25} {'Macro-F1':>10} {'Normal-F1':>12} {'FPR':>8}")
        for name, m in ablation.items():
            print(f"{name:<25} {m['macro_f1']:>10.4f} {m['normal_f1']:>12.4f} {m['fpr']:>8.4f}")

    if args.window:
        logger.info("\n-- Running Window Size Ablation --")
        df_tr = load_dataset("ciciot2023")
        df_train, df_val, df_test = split_dataset(df_tr)
        win_results = window_ablation(scaler, df_train, df_val, df_test)
        all_results["window_ablation"] = win_results
        print("\nTable VII — Window Size Ablation:")
        for W, m in win_results.items():
            star = " (selected)" if "W=10" in W else ""
            print(f"  {W}{star}: Macro-F1 = {m['macro_f1']:.4f}")

    out = RESULT_DIR / "evaluation_results.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"\nAll results saved to {out}")


if __name__ == "__main__":
    main()
