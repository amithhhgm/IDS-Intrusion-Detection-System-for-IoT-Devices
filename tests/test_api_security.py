"""FastAPI service security and boundary tests."""

import importlib
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def api_module(monkeypatch):
    module = importlib.import_module("dashboard.api")
    monkeypatch.setenv("XAI_IDS_API_KEY", "test-api-key")
    module._state.update({
        "lgbm": object(),
        "scaler": object(),
        "shap_exp": object(),
        "llm_exp": None,
    })
    module._rate_limit_history.clear()
    monkeypatch.setattr(module, "RATE_LIMIT_REQUESTS", 2)
    monkeypatch.setattr(module, "RATE_LIMIT_WINDOW_SECONDS", 60)
    monkeypatch.setattr(module, "MAX_REQUEST_BYTES", 16384)
    return module


def test_prediction_requires_api_key(api_module):
    client = TestClient(api_module.app)

    response = client.post("/predict", json={"features": [0.0] * 78})

    assert response.status_code == 401


def test_model_info_requires_api_key(api_module):
    client = TestClient(api_module.app)

    response = client.get("/model/info")

    assert response.status_code == 401


def test_prediction_rejects_nan_and_extra_fields(api_module):
    client = TestClient(api_module.app)
    headers = {"X-API-Key": "test-api-key"}

    nan_payload = b'{"features":[NaN,' + b"0.0," * 76 + b"0.0]}"
    nan_response = client.post("/predict", content=nan_payload, headers=headers)
    extra_response = client.post(
        "/predict", json={"features": [0.0] * 78, "unexpected": True}, headers=headers
    )

    assert nan_response.status_code == 422
    assert extra_response.status_code == 422
    assert "nan" not in nan_response.text.lower()


def test_oversized_request_is_rejected(api_module):
    client = TestClient(api_module.app)
    headers = {"X-API-Key": "test-api-key", "content-length": "20000"}

    response = client.post("/predict", content=b"{}", headers=headers)

    assert response.status_code == 413


def test_prediction_rate_limit_is_enforced(api_module, monkeypatch):
    class FakeScaler:
        def transform(self, values):
            return values

    class FakeModel:
        def predict_single(self, values):
            return 0, 0.9, None

    api_module._state["scaler"] = FakeScaler()
    api_module._state["lgbm"] = FakeModel()
    client = TestClient(api_module.app)
    headers = {"X-API-Key": "test-api-key"}
    payload = {"features": [0.0] * 78}

    first = client.post("/predict", json=payload, headers=headers)
    second = client.post("/predict", json=payload, headers=headers)
    third = client.post("/predict", json=payload, headers=headers)

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429


def test_prediction_returns_503_when_model_is_unavailable(api_module):
    api_module._state["lgbm"] = None
    client = TestClient(api_module.app)
    response = client.post(
        "/predict", json={"features": [0.0] * 78}, headers={"X-API-Key": "test-api-key"}
    )

    assert response.status_code == 503
