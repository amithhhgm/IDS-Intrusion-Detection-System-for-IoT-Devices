"""XAI-IDS: ONNX INT8 Export — edge deployment for Raspberry Pi 4 (<2ms, <15MB target)."""

import numpy as np
import logging
import time
from pathlib import Path
from typing import Optional

from config import MODEL_DIR, N_CLASSES

logger = logging.getLogger(__name__)


def export_lgbm_to_onnx(
    lgbm_model, X_sample: np.ndarray,
    output_path: Optional[Path] = None, quantize: bool = True
) -> Path:
    """Export LightGBM -> ONNX with optional INT8 post-training quantisation."""
    try:
        import onnx
        from onnxmltools import convert_lightgbm
        from onnxmltools.convert.common.data_types import FloatTensorType
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError as e:
        raise ImportError(f"Missing dependency: {e}\nRun: pip install onnxmltools onnxruntime onnx")

    output_path = output_path or MODEL_DIR / "lightgbm_model.onnx"
    quant_path = output_path.parent / "lightgbm_int8.onnx"
    n_features = X_sample.shape[1]
    initial_types = [("X", FloatTensorType([None, n_features]))]

    logger.info("Converting LightGBM -> ONNX (FP32)...")
    booster = lgbm_model.booster if hasattr(lgbm_model, "booster") else lgbm_model
    onnx_model = convert_lightgbm(booster, initial_types=initial_types, target_opset=13)
    onnx.save(onnx_model, str(output_path))

    fp32_size = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"FP32 ONNX saved: {output_path} ({fp32_size:.1f} MB)")

    if quantize:
        logger.info("Applying INT8 dynamic quantisation...")
        quantize_dynamic(str(output_path), str(quant_path), weight_type=QuantType.QUInt8)
        int8_size = quant_path.stat().st_size / (1024 * 1024)
        compression = (1 - int8_size / fp32_size) * 100
        logger.info(f"INT8 ONNX: {quant_path} — FP32 {fp32_size:.1f}MB -> INT8 {int8_size:.1f}MB "
                    f"({compression:.1f}% reduction)")
        return quant_path

    return output_path


class ONNXInferenceEngine:
    """ONNX Runtime inference engine — targets 1.83ms per-packet on Raspberry Pi 4."""

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = model_path or MODEL_DIR / "lightgbm_int8.onnx"
        self.session = None
        self.input_name = None
        self.output_name = None
        self._load()

    def _load(self):
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("Run: pip install onnxruntime")

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        logger.info(f"ONNX engine loaded: {self.model_path}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = X.astype(np.float32)
        outputs = self.session.run([self.output_name], {self.input_name: X})
        return np.array(outputs[0]).flatten().astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = X.astype(np.float32)
        output_names = [o.name for o in self.session.get_outputs()]
        prob_name = next((n for n in output_names if "prob" in n.lower()), None)
        if prob_name is None:
            labels = self.predict(X)
            proba = np.zeros((len(labels), N_CLASSES))
            proba[np.arange(len(labels)), labels] = 1.0
            return proba
        outputs = self.session.run([prob_name], {self.input_name: X})
        return np.array(outputs[0])

    def predict_single(self, x: np.ndarray):
        x2d = x.reshape(1, -1).astype(np.float32)
        t0 = time.perf_counter()
        label = int(self.predict(x2d)[0])
        latency_ms = (time.perf_counter() - t0) * 1000
        return label, latency_ms

    def benchmark(self, X: np.ndarray, n_runs: int = 10000) -> dict:
        times = []
        for i in range(n_runs):
            x = X[i % len(X)]
            _, lat = self.predict_single(x)
            times.append(lat)
        times = np.array(times)
        stats = {
            "n_runs": n_runs, "mean_ms": round(times.mean(), 3), "std_ms": round(times.std(), 3),
            "p50_ms": round(np.percentile(times, 50), 3), "p95_ms": round(np.percentile(times, 95), 3),
            "p99_ms": round(np.percentile(times, 99), 3), "min_ms": round(times.min(), 3), "max_ms": round(times.max(), 3),
        }
        logger.info(f"ONNX Benchmark ({n_runs} runs): {stats}")
        return stats

    @property
    def model_size_mb(self) -> float:
        return self.model_path.stat().st_size / (1024 * 1024)
