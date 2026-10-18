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


def test_api_rate_limit_tracking_is_bounded_and_does_not_store_api_keys(api_module, monkeypatch):
    from starlette.requests import Request

    monkeypatch.setattr(api_module, "MAX_RATE_LIMIT_CLIENTS", 16)
    for index in range(200):
        api_key = f"fake-api-key-{index}"
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/",
            "raw_path": b"/",
            "query_string": b"",
            "headers": [(b"x-api-key", api_key.encode())],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
            "scheme": "http",
        }
        api_module._check_rate_limit(Request(scope))

    assert len(api_module._rate_limit_history) <= 16
    assert all(
        len(history) <= api_module.RATE_LIMIT_REQUESTS
        for history in api_module._rate_limit_history.values()
    )
    assert all("fake-api-key-" not in key for key in api_module._rate_limit_history)


def test_health_reports_capture_model_ood_and_counters(api_module, tmp_path, monkeypatch):
    from dashboard.production import publish_capture_status

    monkeypatch.setattr(api_module, "CAPTURE_STATUS_PATH", tmp_path / "capture.json")
    publish_capture_status(
        api_module.CAPTURE_STATUS_PATH,
        {
            "capture_status": "running",
            "capture_error": None,
            "last_packet_time": 123.0,
            "alert_count": 4,
            "withheld_count": 8,
            "capture_metrics": {"packets_captured": 10},
        },
    )
    api_module._state["ood_reference_loaded"] = True

    response = api_module.health()

    assert response["model_loaded"] is True
    assert response["ood_reference_loaded"] is True
    assert response["capture_status"] == "running"
    assert response["last_packet_time"] == 123.0
    assert response["alert_count"] == 4
    assert response["withheld_count"] == 8
    assert response["capture_metrics"]["packets_captured"] == 10
