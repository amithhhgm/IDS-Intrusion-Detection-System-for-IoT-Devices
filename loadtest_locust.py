"""Locust load test for the containerized XAI-IDS API.

Examples:
  locust -f loadtest_locust.py --headless --host http://localhost:8000 \
    --users 10 --spawn-rate 1 --run-time 60s --tags predict
  locust -f loadtest_locust.py --headless --host http://localhost:8000 \
    --users 10 --spawn-rate 1 --run-time 60s --tags explain

Set XAI_IDS_API_KEY in the environment. Test rows are loaded from the local
ToN-IoT dataset and scaled with the saved production scaler.
"""

import os
import random
import threading
from pathlib import Path

import numpy as np
from locust import HttpUser, between, task, tag

ROOT = Path(__file__).resolve().parent
API_KEY = os.environ.get("XAI_IDS_API_KEY", "")
LOAD_MODE = os.environ.get("XAI_IDS_LOAD_MODE", "random").lower()
UNIQUE_SEED = int(os.environ.get("XAI_IDS_UNIQUE_SEED", "42"))
_unique_lock = threading.Lock()
_unique_cursor = 0


def load_test_features() -> np.ndarray:
    from data.loader import load_ton_iot
    from data.preprocessing import load_scaler, scale, split_dataset
    from data.schema import FEATURE_NAMES

    frame = load_ton_iot(target_column="type", network_only=True)
    _, _, test_df = split_dataset(frame)
    scaler = load_scaler()
    features = scale(test_df[FEATURE_NAMES].values, scaler)
    if features.ndim != 2 or features.shape[1] != 78:
        raise ValueError(f"Expected test features with shape (N, 78), got {features.shape}")
    if not np.isfinite(features).all():
        raise ValueError("Test feature rows contain non-finite values")
    return features


TEST_FEATURES = load_test_features()
_unique_order = np.random.default_rng(UNIQUE_SEED).permutation(len(TEST_FEATURES))


def next_unique_index() -> int:
    """Return a process-wide non-repeating test-row index for one run."""
    global _unique_cursor
    with _unique_lock:
        if _unique_cursor >= len(_unique_order):
            raise RuntimeError("Unique test rows exhausted; reduce run duration or users")
        index = int(_unique_order[_unique_cursor])
        _unique_cursor += 1
        return index


class XAIIDSUser(HttpUser):
    wait_time = between(0.01, 0.05)

    def on_start(self):
        if not API_KEY:
            raise RuntimeError("Set XAI_IDS_API_KEY before running the load test")
        if LOAD_MODE not in {"random", "unique"}:
            raise RuntimeError("XAI_IDS_LOAD_MODE must be 'random' or 'unique'")
        self.headers = {"X-API-Key": API_KEY}
        self.random = random.Random()

    def _payload(self):
        index = next_unique_index() if LOAD_MODE == "unique" else self.random.randrange(len(TEST_FEATURES))
        row = TEST_FEATURES[index]
        return {"features": row.astype(float).tolist(), "source_ip": "192.0.2.10"}

    @tag("predict")
    @task(9)
    def predict(self):
        with self.client.post(
            "/predict", json=self._payload(), headers=self.headers,
            name="POST /predict", catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.text[:120]}")

    @tag("explain")
    @task(1)
    def explain(self):
        payload = self._payload()
        payload["include_llm"] = False
        with self.client.post(
            "/explain", json=payload, headers=self.headers,
            name="POST /explain", catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.text[:120]}")
