"""Concurrent SHAP cache persistence tests."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from xai.shap_explainer import TreeSHAPExplainer


class FakeTreeExplainer:
    expected_value = np.zeros(10)

    def shap_values(self, features):
        return np.zeros((1, 78, 10), dtype=np.float32)


def test_shap_cache_handles_concurrent_unique_writes(tmp_path):
    explainer = TreeSHAPExplainer(cache_path=tmp_path / "shap_cache.json")
    explainer.explainer = FakeTreeExplainer()
    rows = [np.full(78, index, dtype=np.float32) for index in range(100)]

    with ThreadPoolExecutor(max_workers=20) as pool:
        results = list(pool.map(explainer.explain_local, rows))

    assert len(results) == 100
    assert len(explainer.cache) == 100
    with (tmp_path / "shap_cache.json").open() as cache_file:
        assert len(json.load(cache_file)) == 100
