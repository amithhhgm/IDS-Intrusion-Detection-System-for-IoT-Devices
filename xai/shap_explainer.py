"""XAI-IDS: TreeSHAP Explainer — exact Shapley values, no approximation."""

import numpy as np
import pandas as pd
import shap
import json
import logging
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from data.schema import FEATURE_NAMES
from config import SHAP as CFG, MODEL_DIR, LABEL_MAP

logger = logging.getLogger(__name__)


class TreeSHAPExplainer:
    """TreeSHAP wrapper for LightGBM. Exact O(TLD^2) computation. Target: <5ms per alert."""

    def __init__(self, model=None, cache_path: Optional[Path] = None):
        self.explainer: Optional[shap.TreeExplainer] = None
        self.global_importance_: Optional[pd.DataFrame] = None
        self.cache: Dict[str, dict] = {}
        self.cache_path = cache_path or MODEL_DIR / "shap_cache.json"
        self._cache_lock = threading.Lock()
        self._cache_persist_lock = threading.Lock()
        self._load_cache()
        if model is not None:
            self.fit(model)

    def fit(self, lgbm_model) -> "TreeSHAPExplainer":
        booster = lgbm_model.booster if hasattr(lgbm_model, "booster") else lgbm_model
        self.explainer = shap.TreeExplainer(booster, feature_perturbation="interventional")
        logger.info("TreeSHAP explainer fitted")
        return self

    def explain_local(self, x: np.ndarray, class_idx: Optional[int] = None) -> Dict:
        """Local SHAP values for a single prediction. Target: <5ms."""
        x2d = x.reshape(1, -1)
        cache_key = self._cache_key(x)
        with self._cache_lock:
            cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        shap_values = self.explainer.shap_values(x2d)
        latency_ms = (time.perf_counter() - t0) * 1000

        # Normalise SHAP output across library versions:
        # - list of (N, F) arrays, one per class (older SHAP)
        # - single (N, F, C) array (newer SHAP, multiclass)
        # - single (N, F) array (binary/regression)
        if isinstance(shap_values, list):
            n_classes_sv = len(shap_values)
            get_class_vec = lambda c: shap_values[c][0]
        elif shap_values.ndim == 3:
            n_classes_sv = shap_values.shape[2]
            get_class_vec = lambda c: shap_values[0, :, c]
        else:
            n_classes_sv = 1
            get_class_vec = lambda c: shap_values[0]

        if class_idx is None:
            expected_values = self.explainer.expected_value
            if isinstance(expected_values, (list, np.ndarray)) and n_classes_sv > 1:
                base_vals = np.array([
                    expected_values[c] + get_class_vec(c).sum() for c in range(n_classes_sv)
                ])
                class_idx = int(np.argmax(base_vals))
            else:
                class_idx = 0

        class_idx = min(class_idx, n_classes_sv - 1)
        sv = get_class_vec(class_idx)
        top_k = CFG["top_k"]
        top_idx = np.argsort(np.abs(sv))[::-1][:top_k]

        result = {
            "latency_ms": round(latency_ms, 3),
            "class_idx": class_idx,
            "class_name": LABEL_MAP.get(class_idx, str(class_idx)),
            "top_features": [
                {"rank": i + 1, "name": FEATURE_NAMES[j], "shap_value": round(float(sv[j]), 6),
                 "feature_value": round(float(x2d[0, j]), 4)}
                for i, j in enumerate(top_idx)
            ],
            "all_shap_values": sv.tolist(),
            "expected_value": float(np.ravel(self.explainer.expected_value)[
                                    min(class_idx, np.size(self.explainer.expected_value) - 1)])
                              if isinstance(self.explainer.expected_value, (list, np.ndarray))
                              else float(self.explainer.expected_value),
        }
        with self._cache_lock:
            self.cache[cache_key] = result
        self._maybe_save_cache()
        return result

    def explain_batch(self, X: np.ndarray, batch_size: int = 256) -> List[np.ndarray]:
        """
        Batch SHAP computation (used for global importance).
        Always returns a list of (N, F) arrays, one per class, regardless of
        the SHAP library version's native output format.
        """
        logger.info(f"Computing SHAP values for {len(X)} samples...")
        all_shap = None
        for i in range(0, len(X), batch_size):
            X_batch = X[i: i + batch_size]
            sv = self.explainer.shap_values(X_batch)

            if isinstance(sv, list):
                sv_list = sv
            elif sv.ndim == 3:          # (N, F, C) — newer SHAP multiclass
                sv_list = [sv[:, :, c] for c in range(sv.shape[2])]
            else:                        # (N, F) — binary/regression
                sv_list = [sv]

            if all_shap is None:
                all_shap = [s.copy() for s in sv_list]
            else:
                for c in range(len(sv_list)):
                    all_shap[c] = np.vstack([all_shap[c], sv_list[c]])

            if (i // batch_size) % 10 == 0:
                logger.info(f"  SHAP batch {i}/{len(X)}")
        return all_shap

    def compute_global_importance(self, X: np.ndarray, save: bool = True) -> pd.DataFrame:
        """Global importance = mean(|SHAP_j|). Batched, run periodically not per-alert."""
        shap_values = self.explain_batch(X)
        if isinstance(shap_values, list):
            mean_abs = np.mean([np.abs(sv) for sv in shap_values], axis=0)
        else:
            mean_abs = np.abs(shap_values)

        global_imp = mean_abs.mean(axis=0)
        global_std = mean_abs.std(axis=0)

        df = pd.DataFrame({
            "feature": FEATURE_NAMES, "importance_mean": global_imp, "importance_std": global_std,
        }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        self.global_importance_ = df

        if save:
            path = MODEL_DIR / "global_shap_importance.csv"
            df.to_csv(path, index=False)
            logger.info(f"Global SHAP importance saved to {path}")
            logger.info(f"Top-10:\n{df.head(10).to_string()}")
        return df

    def faithfulness_ablation(
        self, lgbm_model, X_test: np.ndarray, y_test: np.ndarray,
        top_k_range: List[int] = [1, 2, 3, 4, 5]
    ) -> Dict:
        """
        Feature ablation faithfulness test. Sequentially removes top-k SHAP features
        and measures accuracy drop. Target: ΔAcc > 15 p.p. when top-5 removed.
        """
        from sklearn.metrics import f1_score
        logger.info("Running feature ablation faithfulness test...")

        if self.global_importance_ is None:
            self.compute_global_importance(X_test[:1000])

        ranked_features = self.global_importance_["feature"].tolist()
        ranked_indices = [FEATURE_NAMES.index(f) for f in ranked_features]

        baseline_preds = lgbm_model.predict(X_test)
        baseline_f1 = f1_score(y_test, baseline_preds, average="macro", zero_division=0)

        results = {"baseline_f1": round(baseline_f1, 4), "ablation": {}}
        for k in top_k_range:
            X_ablated = X_test.copy()
            for i in range(k):
                X_ablated[:, ranked_indices[i]] = 0.0
            preds = lgbm_model.predict(X_ablated)
            f1 = f1_score(y_test, preds, average="macro", zero_division=0)
            delta = (baseline_f1 - f1) * 100
            results["ablation"][f"top_{k}"] = {
                "f1": round(f1, 4), "delta_pp": round(delta, 2), "faithful": delta > 15.0
            }
            logger.info(f"  Top-{k} removed: F1={f1:.4f}, ΔAcc={delta:.1f} p.p.")

        faithful = results["ablation"].get("top_5", {}).get("faithful", False)
        logger.info(f"Faithfulness (ΔAcc top-5 > 15 p.p.): {faithful}")
        return results

    def _cache_key(self, x: np.ndarray) -> str:
        return str(hash(x.tobytes()))

    def _load_cache(self):
        with self._cache_lock:
            if self.cache_path.exists():
                try:
                    with open(self.cache_path) as f:
                        self.cache = json.load(f)
                    logger.info(f"SHAP cache loaded: {len(self.cache)} entries")
                except Exception:
                    self.cache = {}

    def _maybe_save_cache(self):
        with self._cache_lock:
            if len(self.cache) % 50 != 0:
                return
            snapshot = dict(self.cache)

        # Serialize persistence writes separately so concurrent snapshots cannot
        # truncate or interleave the same cache file.
        with self._cache_persist_lock:
            with open(self.cache_path, "w") as f:
                json.dump(snapshot, f)
