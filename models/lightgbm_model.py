"""XAI-IDS: LightGBM Detection Model — TreeSHAP-native, edge-deployable."""

import numpy as np
import joblib
import logging
import time
from pathlib import Path
from typing import Tuple, Dict, Optional

import lightgbm as lgb
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, confusion_matrix

from config import LGBM_PARAMS, LGBM_EARLY_STOP, MODEL_DIR, LABEL_MAP, N_CLASSES

logger = logging.getLogger(__name__)


class LightGBMDetector:
    """LightGBM IoT IDS with TreeSHAP support. Target: sub-2ms inference on edge."""

    def __init__(self, params: Optional[Dict] = None):
        self.params = params or LGBM_PARAMS.copy()
        self.params.setdefault("num_class", N_CLASSES)
        self.model: Optional[lgb.LGBMClassifier] = None
        self.feature_importances_: Optional[np.ndarray] = None
        self.training_time_: float = 0.0

    def build(self) -> lgb.LGBMClassifier:
        self.model = lgb.LGBMClassifier(**self.params)
        return self.model

    def train(
        self, X_train: np.ndarray, y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None
    ) -> "LightGBMDetector":
        if self.model is None:
            self.build()

        callbacks = [lgb.log_evaluation(period=50)]
        eval_set = [(X_val, y_val)] if X_val is not None else None
        if eval_set:
            callbacks.append(lgb.early_stopping(stopping_rounds=LGBM_EARLY_STOP))

        class_count = len(self.model.classes_) if hasattr(self.model, "classes_") else self.params.get("num_class", N_CLASSES)
        logger.info(f"Training LightGBM: {X_train.shape[0]:,} samples, "
                f"{X_train.shape[1]} features, {class_count} classes")
        t0 = time.time()
        self.model.fit(X_train, y_train, eval_set=eval_set, callbacks=callbacks)
        self.training_time_ = time.time() - t0
        self.feature_importances_ = self.model.feature_importances_
        logger.info(f"Training complete in {self.training_time_:.1f}s "
                    f"({self.training_time_/60:.1f} min)")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict_single(self, x: np.ndarray) -> Tuple[int, float, np.ndarray]:
        """Single-sample prediction. Target <2ms on Raspberry Pi 4."""
        x2d = x.reshape(1, -1)
        proba = self.model.predict_proba(x2d)[0]
        label = int(np.argmax(proba))
        confidence = float(proba[label])
        return label, confidence, proba

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray, dataset_name: str = "test") -> Dict:
        y_pred = self.predict(X_test)

        macro_f1   = f1_score(y_test, y_pred, average="macro", zero_division=0)
        macro_prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        macro_rec  = recall_score(y_test, y_pred, average="macro", zero_division=0)

        class_ids = list(getattr(self.model, "classes_", range(self.params.get("num_class", N_CLASSES))))
        cm = confusion_matrix(y_test, y_pred, labels=class_ids)
        fp = cm.sum(axis=0) - np.diag(cm)
        tn = cm.sum() - (cm.sum(axis=1) + cm.sum(axis=0) - np.diag(cm))
        fpr = (fp / (fp + tn + 1e-10)).mean()

        report = classification_report(
            y_test, y_pred, labels=class_ids,
            target_names=[LABEL_MAP.get(int(i), str(i)) for i in class_ids],
            zero_division=0, output_dict=True
        )

        metrics = {
            "dataset": dataset_name,
            "macro_f1": round(macro_f1, 4),
            "macro_prec": round(macro_prec, 4),
            "macro_rec": round(macro_rec, 4),
            "fpr": round(float(fpr), 4),
            "per_class": report,
        }
        logger.info(f"[{dataset_name}] F1={macro_f1:.4f} Prec={macro_prec:.4f} "
                    f"Rec={macro_rec:.4f} FPR={fpr:.4f} ({fpr*100:.2f}%)")
        return metrics

    def benchmark_latency(self, X: np.ndarray, n_runs: int = 1000) -> Dict:
        times = []
        for i in range(n_runs):
            x = X[i % len(X)]
            t0 = time.perf_counter()
            self.predict_single(x)
            times.append((time.perf_counter() - t0) * 1000)
        return {
            "mean_ms": round(np.mean(times), 3), "std_ms": round(np.std(times), 3),
            "p95_ms": round(np.percentile(times, 95), 3), "p99_ms": round(np.percentile(times, 99), 3),
            "min_ms": round(np.min(times), 3), "max_ms": round(np.max(times), 3),
        }

    def save(self, path: Optional[Path] = None):
        path = path or MODEL_DIR / "lightgbm_model.pkl"
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")

    def load(self, path: Optional[Path] = None) -> "LightGBMDetector":
        path = path or MODEL_DIR / "lightgbm_model.pkl"
        self.model = joblib.load(path)
        logger.info(f"Model loaded from {path}")
        return self

    def save_lgb_format(self, path: Optional[Path] = None):
        path = path or MODEL_DIR / "lightgbm_model.txt"
        self.model.booster_.save_model(str(path))
        logger.info(f"LightGBM native model saved to {path}")

    @property
    def booster(self):
        return self.model.booster_
