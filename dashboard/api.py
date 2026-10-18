"""
XAI-IDS: FastAPI Inference Server
Serves LightGBM predictions + XAI explanations over REST API.
Edge devices call /predict (fast path); server runs /explain (SHAP/LIME/LLM).

Run: uvicorn dashboard.api:app --host 0.0.0.0 --port 8000
"""

import sys
import time
import logging
import hmac
import hashlib
import os
import threading
from collections import OrderedDict, deque
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from config import LABEL_MAP, LOG_DIR, MODEL_DIR
from dashboard.artifact_integrity import verify_artifacts
from dashboard.production import (
    capture_status_path,
    configure_json_logging,
    read_capture_status,
)
from data.schema import FEATURE_NAMES
from data.preprocessing import load_scaler, scale
from models.lightgbm_model import LightGBMDetector
from xai.shap_explainer import TreeSHAPExplainer
from xai.lime_explainer import LIMEExplainer
from xai.llm_explainer import LLMExplainer

logger = configure_json_logging(
    LOG_DIR,
    logger_name="api",
    level=os.getenv("XAI_IDS_LOG_LEVEL", "INFO"),
)

API_KEY_ENV = "XAI_IDS_API_KEY"
RATE_LIMIT_REQUESTS = int(os.getenv("XAI_IDS_RATE_LIMIT_REQUESTS", "30"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("XAI_IDS_RATE_LIMIT_WINDOW_SECONDS", "60"))
MAX_REQUEST_BYTES = int(os.getenv("XAI_IDS_MAX_REQUEST_BYTES", "16384"))
_rate_limit_lock = threading.Lock()
MAX_RATE_LIMIT_CLIENTS = 4096
_rate_limit_history: OrderedDict[str, deque[float]] = OrderedDict()
CAPTURE_STATUS_PATH = capture_status_path(LOG_DIR / "capture_status.json")

app = FastAPI(
    title="XAI-IDS Inference API",
    description="Real-time IoT intrusion detection with explainability",
    version="1.0.0",
)

# ── Global model state ─────────────────────────────────────────
_state = {
    "lgbm": None,
    "scaler": None,
    "shap_exp": None,
    "lime_exp": None,
    "llm_exp": None,
    "ood_reference_loaded": False,
}


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    features: List[float] = Field(..., min_length=78, max_length=78,
                                    description="78-dim feature vector")
    source_ip: Optional[str] = Field(default="unknown", max_length=45)

    @field_validator("features")
    @classmethod
    def features_must_be_finite(cls, value):
        if not all(np.isfinite(item) for item in value):
            raise ValueError("features must contain only finite numbers")
        return value

    @field_validator("source_ip")
    @classmethod
    def source_ip_must_be_safe(cls, value):
        if value is not None and any(char in value for char in "\r\n"):
            raise ValueError("source_ip contains invalid characters")
        return value


class PredictionResponse(BaseModel):
    label: int
    class_name: str
    confidence: float
    latency_ms: float


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    features: List[float] = Field(..., min_length=78, max_length=78)
    source_ip: Optional[str] = Field(default="unknown", max_length=45)
    include_llm: bool = True

    @field_validator("features")
    @classmethod
    def features_must_be_finite(cls, value):
        if not all(np.isfinite(item) for item in value):
            raise ValueError("features must contain only finite numbers")
        return value

    @field_validator("source_ip")
    @classmethod
    def source_ip_must_be_safe(cls, value):
        if value is not None and any(char in value for char in "\r\n"):
            raise ValueError("source_ip contains invalid characters")
        return value


def require_api_key(api_key: Optional[str] = Header(default=None, alias="X-API-Key")):
    """Require a configured API key without logging or exposing its value."""
    expected = os.getenv(API_KEY_ENV)
    if not expected:
        raise HTTPException(503, "API authentication is not configured")
    if not api_key or not hmac.compare_digest(api_key, expected):
        raise HTTPException(401, "Invalid or missing API key", headers={"WWW-Authenticate": "ApiKey"})
    return "api-key"


def _rate_limit_key(request: Request) -> str:
    key = request.headers.get("X-API-Key")
    return "anonymous" if not key else hashlib.sha256(key.encode("utf-8")).hexdigest()


def _caller_id(request: Request) -> str:
    key = request.headers.get("X-API-Key")
    if not key:
        return "anonymous"
    return f"key:{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"


def _check_rate_limit(request: Request):
    now = time.monotonic()
    key = _rate_limit_key(request)
    with _rate_limit_lock:
        for stale_key, stale_history in list(_rate_limit_history.items()):
            while stale_history and now - stale_history[0] >= RATE_LIMIT_WINDOW_SECONDS:
                stale_history.popleft()
            if not stale_history:
                _rate_limit_history.pop(stale_key, None)
        history = _rate_limit_history.get(key)
        if history is None:
            while len(_rate_limit_history) >= MAX_RATE_LIMIT_CLIENTS:
                _rate_limit_history.popitem(last=False)
            history = deque(maxlen=max(RATE_LIMIT_REQUESTS, 1))
            _rate_limit_history[key] = history
        else:
            _rate_limit_history.move_to_end(key)
        if len(history) >= RATE_LIMIT_REQUESTS:
            raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": str(RATE_LIMIT_WINDOW_SECONDS)})
        history.append(now)


@app.middleware("http")
async def request_audit_middleware(request: Request, call_next):
    started = time.perf_counter()
    if request.headers.get("content-length"):
        try:
            if int(request.headers["content-length"]) > MAX_REQUEST_BYTES:
                return JSONResponse(status_code=413, content={"detail": "Request body too large"})
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid content length"})
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request_failed method=%s path=%s", request.method, request.url.path)
        raise
    logger.info(
        "request method=%s path=%s status=%d duration_ms=%.2f caller=%s",
        request.method, request.url.path, response.status_code,
        (time.perf_counter() - started) * 1000,
        _caller_id(request),
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    logger.warning("request_validation_failed method=%s path=%s errors=%d", request.method, request.url.path, len(exc.errors()))
    return JSONResponse(status_code=422, content={"detail": "Invalid request"})


@app.on_event("startup")
def load_models():
    logger.info("Loading models...")
    verify_artifacts()
    lgbm = LightGBMDetector()
    try:
        lgbm.load()
        _state["lgbm"] = lgbm
        _state["scaler"] = load_scaler()
        _state["shap_exp"] = TreeSHAPExplainer(lgbm)
        _state["llm_exp"] = LLMExplainer()
        from data.ood import load_ood_guard

        load_ood_guard()
        _state["ood_reference_loaded"] = True
        logger.info("✓ Models loaded successfully")
    except Exception as e:
        logger.error(f"Model loading failed: {e}. API will run in degraded mode.")


@app.get("/")
def root():
    return {
        "service": "XAI-IDS Inference API",
        "status": "healthy" if _state["lgbm"] is not None else "degraded",
        "endpoints": ["/predict", "/explain", "/health", "/model/info"],
    }


@app.get("/health")
def health():
    capture = read_capture_status(CAPTURE_STATUS_PATH)
    return {
        "status": "ok" if _state["lgbm"] is not None else "model_not_loaded",
        "model_loaded": _state["lgbm"] is not None,
        "ood_reference_loaded": _state["ood_reference_loaded"],
        "capture_status": capture.get("capture_status", "status_unavailable"),
        "capture_error": capture.get("capture_error"),
        "last_packet_time": capture.get("last_packet_time"),
        "alert_count": capture.get("alert_count", 0),
        "withheld_count": capture.get("withheld_count", 0),
        "capture_metrics": capture.get("capture_metrics", {}),
    }


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    if os.getenv("XAI_IDS_ENABLE_PROMETHEUS_METRICS", "false").lower() not in {
        "1", "true", "yes", "on"
    }:
        raise HTTPException(404, "Metrics endpoint is disabled")
    status = health()
    capture_metrics = status["capture_metrics"]
    counters = {
        "xai_ids_alerts_total": status["alert_count"],
        "xai_ids_withheld_flows_total": status["withheld_count"],
        "xai_ids_packets_captured_total": capture_metrics.get("packets_captured", 0),
        "xai_ids_rule_alerts_total": capture_metrics.get("rule_alerts_raised", 0),
        "xai_ids_ip_flows_built_total": capture_metrics.get("ip_flows_built", 0),
    }
    body = "\n".join(f"{name} {value}" for name, value in counters.items()) + "\n"
    return PlainTextResponse(body, media_type="text/plain; version=0.0.4")


@app.get("/model/info", dependencies=[Depends(require_api_key)])
def model_info():
    return {
        "n_features": len(FEATURE_NAMES),
        "n_classes": len(LABEL_MAP),
        "classes": LABEL_MAP,
        "feature_names": FEATURE_NAMES,
    }


@app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(require_api_key), Depends(_check_rate_limit)])
def predict(req: PredictionRequest):
    """
    Fast prediction endpoint — edge devices call this.
    No XAI computation here (target: <2ms).
    """
    if _state["lgbm"] is None:
        raise HTTPException(503, "Model not loaded")

    try:
        x = np.array(req.features, dtype=np.float32).reshape(1, -1)
        x_scaled = scale(x, _state["scaler"])[0]
        t0 = time.perf_counter()
        label, confidence, _ = _state["lgbm"].predict_single(x_scaled)
        latency_ms = (time.perf_counter() - t0) * 1000
    except (ValueError, TypeError, FloatingPointError):
        logger.warning("prediction_input_or_scaler_failure")
        raise HTTPException(422, "Input could not be processed")
    except Exception:
        logger.exception("prediction_model_failure")
        raise HTTPException(503, "Prediction service unavailable")

    return PredictionResponse(
        label=label,
        class_name=LABEL_MAP.get(label, str(label)),
        confidence=confidence,
        latency_ms=round(latency_ms, 3),
    )


@app.post("/explain", dependencies=[Depends(require_api_key), Depends(_check_rate_limit)])
def explain(req: ExplainRequest):
    """
    Full XAI explanation endpoint — server-side only.
    Returns SHAP, LIME, and LLM explanations.
    """
    if _state["lgbm"] is None or _state["shap_exp"] is None:
        raise HTTPException(503, "Model or SHAP explainer not loaded")

    try:
        x = np.array(req.features, dtype=np.float32).reshape(1, -1)
        x_scaled = scale(x, _state["scaler"])[0]
        label, confidence, _ = _state["lgbm"].predict_single(x_scaled)
        shap_result = _state["shap_exp"].explain_local(x_scaled, class_idx=label)
    except (ValueError, TypeError, FloatingPointError):
        logger.warning("explanation_input_or_scaler_failure")
        raise HTTPException(422, "Input could not be processed")
    except Exception:
        logger.exception("explanation_service_failure")
        raise HTTPException(503, "Explanation service unavailable")

    response = {
        "prediction": {
            "label": label,
            "class_name": LABEL_MAP.get(label, str(label)),
            "confidence": confidence,
        },
        "shap": shap_result,
    }

    # LLM
    if req.include_llm and _state["llm_exp"] is not None:
        llm_result = _state["llm_exp"].explain(
            shap_result, confidence, req.source_ip
        )
        response["llm"] = llm_result

    return response


@app.get("/xai/global-importance", dependencies=[Depends(require_api_key)])
def global_importance():
    """Return cached global SHAP feature importance."""
    import pandas as pd
    path = MODEL_DIR / "global_shap_importance.csv"
    if not path.exists():
        raise HTTPException(404, "Global importance not computed yet. Run train.py first.")
    try:
        df = pd.read_csv(path)
    except Exception:
        logger.exception("global_importance_read_failure")
        raise HTTPException(503, "Global importance unavailable")
    return df.to_dict(orient="records")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
