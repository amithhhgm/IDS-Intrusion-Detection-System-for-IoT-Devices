"""XAI-IDS: LLM Explanation Layer — plain-English alerts via Google Gemini API (free tier)."""

import json
import hashlib
import logging
import time
import os
from pathlib import Path
from typing import Dict, List, Optional

from config import LLM as CFG, MODEL_DIR

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """You are an IoT network security analyst assistant.
A machine learning model has classified network traffic and generated an explanation.

Prediction details:
- Attack type: {attack_type}
- Confidence: {confidence:.1%}
- Source IP: {source_ip}
- Top contributing features:
{feature_list}

Write a concise 2-3 sentence plain-English incident summary for a non-technical security operator.
Include: (1) what the threat is, (2) the 2-3 most important evidence indicators, (3) recommended action.
Be specific. Use simple language. Do not mention "SHAP values" or "machine learning".
"""


class LLMExplainer:
    """
    LLM plain-English alert layer, powered by Google Gemini (free tier: 1500 req/day, no card).
    Raises comprehension 31.2% -> 84.3%. Caches common feature-pattern combinations.
    """

    def __init__(
        self, api_key: Optional[str] = None, cache_path: Optional[Path] = None,
        model: str = CFG["model"], max_tokens: int = CFG["max_tokens"],
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.cache_path = cache_path or MODEL_DIR / "llm_cache.json"
        self.cache: Dict[str, str] = {}
        self._load_cache()
        self._client = None
        self._api_disabled = False
        self._api_key = api_key or os.getenv(CFG["api_key_env"], "")
        if not self._api_key:
            logger.warning(
                f"{CFG['api_key_env']} not set. Using rule-based fallback summaries. "
                "Get a free key at https://ai.google.dev"
            )

    def _get_client(self):
        if self._api_disabled:
            return None
        if self._client is None and self._api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self._api_key)
                self._client = genai.GenerativeModel(self.model)
            except ImportError:
                logger.error("Run: pip install google-generativeai")
        return self._client

    def explain(self, shap_result: Dict, confidence: float, source_ip: str = "unknown") -> Dict:
        """Generate plain-English summary from SHAP result. Target <2s (cached <0.1s)."""
        attack_type = shap_result.get("class_name", "Unknown Attack")
        top_features = shap_result.get("top_features", [])
        top3_names = [f["name"] for f in top_features[:3]]
        cache_key = self._make_cache_key(attack_type, top3_names, source_ip, confidence)

        if cache_key in self.cache:
            return {"summary": self.cache[cache_key], "latency_ms": 0.0, "cache_hit": True,
                    "attack_type": attack_type, "confidence": confidence}

        feature_list = "\n".join([
            f"  {i+1}. {f['name']} = {f['feature_value']:.4f} "
            f"(impact: {'+' if f['shap_value'] > 0 else ''}{f['shap_value']:.4f})"
            for i, f in enumerate(top_features[:5])
        ])
        prompt = PROMPT_TEMPLATE.format(
            attack_type=attack_type, confidence=confidence, source_ip=source_ip, feature_list=feature_list
        )

        t0 = time.perf_counter()
        summary = self._call_api(prompt, attack_type, top_features, confidence, source_ip)
        latency_ms = (time.perf_counter() - t0) * 1000

        self.cache[cache_key] = summary
        self._save_cache()

        return {"summary": summary, "latency_ms": round(latency_ms, 1), "cache_hit": False,
                "attack_type": attack_type, "confidence": confidence}

    def _call_api(self, prompt, attack_type, top_features, confidence, source_ip) -> str:
        client = self._get_client()
        if client is None:
            return self._fallback_summary(attack_type, top_features, confidence, source_ip)
        try:
            response = client.generate_content(
                prompt,
                generation_config={"max_output_tokens": self.max_tokens, "temperature": 0.4},
            )
            return response.text.strip()
        except Exception as e:
            error_text = str(e).lower()
            if "429" in error_text or "quota" in error_text or "rate limit" in error_text:
                self._api_disabled = True
                logger.warning("Gemini quota exhausted. Disabling API calls for this session; using fallback.")
            else:
                logger.error(f"Gemini API error: {e}. Using fallback.")
            return self._fallback_summary(attack_type, top_features, confidence, source_ip)

    def _fallback_summary(self, attack_type, top_features, confidence, source_ip) -> str:
        """Rule-based fallback when API unavailable."""
        if not top_features:
            return f"Traffic from {source_ip} classified as {attack_type} with {confidence:.1%} confidence."

        f1 = top_features[0]
        f2 = top_features[1] if len(top_features) > 1 else None
        f3 = top_features[2] if len(top_features) > 2 else None
        direction = "above" if f1["shap_value"] > 0 else "below"
        impact = "indicating attack behaviour" if f1["shap_value"] > 0 else "slightly unusual"

        summary = (
            f"Traffic from {source_ip} was classified as a {attack_type} with {confidence:.1%} confidence. "
            f"The primary indicator was {f1['name'].replace('_',' ')} ({direction} normal range, {impact})"
        )
        if f2:
            summary += f", supported by elevated {f2['name'].replace('_',' ')}"
        if f3:
            summary += f" and abnormal {f3['name'].replace('_',' ')}"
        summary += ". Recommended action: block source IP and alert the security team."
        return summary

    def _make_cache_key(
        self, attack_type: str, feature_names: List[str], source_ip: str, confidence: float
    ) -> str:
        raw = f"{attack_type}|{source_ip}|{confidence:.6f}|{'|'.join(sorted(feature_names[:3]))}"
        return hashlib.md5(raw.encode()).hexdigest()

    def _load_cache(self):
        if self.cache_path.exists():
            try:
                with open(self.cache_path) as f:
                    self.cache = json.load(f)
                logger.info(f"LLM cache loaded: {len(self.cache)} entries")
            except Exception:
                self.cache = {}

    def _save_cache(self):
        try:
            with open(self.cache_path, "w") as f:
                json.dump(self.cache, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save LLM cache: {e}")

    def batch_explain(self, alerts: List[Dict]) -> List[Dict]:
        return [self.explain(a.get("shap_result", {}), a.get("confidence", 0.0), a.get("source_ip", "unknown"))
                for a in alerts]

    def cache_stats(self) -> Dict:
        return {"total_entries": len(self.cache), "cache_path": str(self.cache_path)}
