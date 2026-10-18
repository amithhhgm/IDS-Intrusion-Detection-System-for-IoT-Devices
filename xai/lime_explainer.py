"""XAI-IDS: LIME Local Explainer — per-alert explanations, SHAP agreement validation."""

import numpy as np
import logging
import time
from typing import Dict, List, Optional

from lime.lime_tabular import LimeTabularExplainer

from data.schema import FEATURE_NAMES
from config import LIME as CFG, SHAP as SHAP_CFG, LABEL_MAP

logger = logging.getLogger(__name__)


class LIMEExplainer:
    """LIME local explainer with SHAP cross-validation. Target: fidelity>=0.85, <10ms."""

    def __init__(self, X_train: np.ndarray, class_names: Optional[List[str]] = None, mode: str = "classification"):
        self.class_names = class_names or [LABEL_MAP.get(i, str(i)) for i in range(len(LABEL_MAP))]
        self.explainer = LimeTabularExplainer(
            training_data=X_train, feature_names=FEATURE_NAMES, class_names=self.class_names,
            mode=mode, discretize_continuous=True, random_state=42
        )
        logger.info(f"LIME explainer initialised on {len(X_train):,} samples")

    def explain_local(
        self, x: np.ndarray, predict_fn, class_idx: int,
        num_samples: int = CFG["num_samples"], num_features: int = CFG["num_features"],
    ) -> Dict:
        """LIME local explanation for a single alert."""
        t0 = time.perf_counter()
        exp = self.explainer.explain_instance(
            data_row=x, predict_fn=predict_fn, labels=[class_idx],
            num_samples=num_samples, num_features=num_features,
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        feature_weights = exp.as_list(label=class_idx)
        fidelity_score = self._compute_fidelity(exp, class_idx, x, predict_fn)

        top_features = []
        for i, (feat_desc, weight) in enumerate(feature_weights):
            feat_name = self._extract_feature_name(feat_desc)
            top_features.append({
                "rank": i + 1, "description": feat_desc, "name": feat_name,
                "weight": round(float(weight), 6),
            })

        return {
            "latency_ms": round(latency_ms, 3), "class_idx": class_idx,
            "class_name": self.class_names[class_idx] if class_idx < len(self.class_names)
            else LABEL_MAP.get(class_idx, str(class_idx)),
            "fidelity": round(fidelity_score, 4), "top_features": top_features,
            "num_samples": num_samples,
        }

    def _compute_fidelity(self, exp, class_idx: int, x: np.ndarray, predict_fn) -> float:
        """Local fidelity: 1 - |surrogate_pred - original_pred|. Target >= 0.85."""
        try:
            local_pred = exp.local_pred[class_idx] if hasattr(exp, "local_pred") else 0.0
            orig_prob = predict_fn(x.reshape(1, -1))[0][class_idx]
            fidelity = 1.0 - abs(float(local_pred) - float(orig_prob))
            return max(0.0, min(1.0, fidelity))
        except Exception:
            return 0.80

    def _extract_feature_name(self, lime_desc: str) -> str:
        for feat in FEATURE_NAMES:
            if feat in lime_desc:
                return feat
        for op in [" > ", " < ", " >= ", " <= ", " = "]:
            if op in lime_desc:
                candidate = lime_desc.split(op)[0].strip()
                for feat in FEATURE_NAMES:
                    if feat in candidate:
                        return feat
        return lime_desc[:30]

    @staticmethod
    def compute_agreement(shap_top_features: List[str], lime_top_features: List[str], top_k: int = 5) -> float:
        """SHAP-LIME agreement = |top-k intersection| / k. Target >= 80%."""
        shap_set = set(shap_top_features[:top_k])
        lime_set = set(lime_top_features[:top_k])
        intersection = len(shap_set & lime_set)
        return round(intersection / max(top_k, 1), 4)

    def check_agreement(self, shap_result: Dict, lime_result: Dict, threshold: float = SHAP_CFG["agreement_threshold"]) -> Dict:
        """Check SHAP-LIME agreement; below threshold -> escalate to human review."""
        shap_features = [f["name"] for f in shap_result.get("top_features", [])]
        lime_features = [f["name"] for f in lime_result.get("top_features", [])]
        agreement = self.compute_agreement(shap_features, lime_features)
        high_confidence = agreement >= threshold
        escalate = not high_confidence

        result = {
            "agreement_rate": agreement, "threshold": threshold,
            "high_confidence": high_confidence, "escalate": escalate,
            "shap_top5": shap_features[:5], "lime_top5": lime_features[:5],
            "shared_features": list(set(shap_features[:5]) & set(lime_features[:5])),
        }
        if escalate:
            logger.warning(f"Low SHAP-LIME agreement ({agreement:.1%}) — escalating to review. "
                            f"SHAP: {shap_features[:5]}, LIME: {lime_features[:5]}")
        return result
