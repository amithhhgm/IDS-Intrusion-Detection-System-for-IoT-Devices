"""Export the validated LightGBM model to ONNX/INT8 and benchmark parity."""

import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MODEL_DIR, RESULT_DIR  # noqa: E402
from data.loader import load_ciciot2023  # noqa: E402
from data.preprocessing import load_scaler, prepare_test_data  # noqa: E402
from models.lightgbm_model import LightGBMDetector  # noqa: E402
from models.onnx_export import ONNXInferenceEngine, export_lgbm_to_onnx  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("onnx_edge")


def main():
    model = LightGBMDetector().load()
    scaler = load_scaler()
    frame = load_ciciot2023(max_rows_per_file=100)
    X, y = prepare_test_data(frame, scaler)
    X = X[:1000]
    y = y[:1000]

    int8_path = export_lgbm_to_onnx(
        model, X[:10], output_path=MODEL_DIR / "lightgbm_ciciot2023.onnx", quantize=True
    )
    engine = ONNXInferenceEngine(int8_path)
    sklearn_predictions = model.predict(X)
    onnx_predictions = engine.predict(X)
    matching = float(np.mean(sklearn_predictions == onnx_predictions))
    benchmark = engine.benchmark(X[:100], n_runs=1000)
    result = {
        "model": "CICIoT2023 LightGBM",
        "fp32_path": str(MODEL_DIR / "lightgbm_ciciot2023.onnx"),
        "int8_path": str(int8_path),
        "fp32_size_mb": (MODEL_DIR / "lightgbm_ciciot2023.onnx").stat().st_size / 1024 / 1024,
        "int8_size_mb": int8_path.stat().st_size / 1024 / 1024,
        "prediction_parity": matching,
        "benchmark_cpu": benchmark,
        "hardware_note": "Measured on this CPU with ONNX Runtime; Raspberry Pi 4/Jetson Nano require device-specific validation.",
    }
    (RESULT_DIR / "onnx_edge_report.json").write_text(json.dumps(result, indent=2))
    logger.info("ONNX parity=%.4f mean_latency_ms=%.3f", matching, benchmark["mean_ms"])


if __name__ == "__main__":
    main()