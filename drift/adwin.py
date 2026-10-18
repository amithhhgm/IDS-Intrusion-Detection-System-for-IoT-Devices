"""XAI-IDS: ADWIN Concept Drift Detector — Algorithm 2 implementation."""

import numpy as np
import logging
import time
from typing import Callable, Optional, Dict, List
from collections import deque
from river.drift import ADWIN as RiverADWIN

from config import ADWIN as CFG

logger = logging.getLogger(__name__)


class ADWINDriftDetector:
    """
    ADWIN sliding-window drift detector.
    Detection condition: |mu_hat_W0 - mu_hat_W1| >= epsilon_cut
    Parameters: delta=0.002, min_window=300, buffer=5000 samples.
    """

    def __init__(self, delta: float = CFG["delta"], min_window: int = CFG["min_window_length"],
                 buffer_size: int = CFG["buffer_size"], node_id: int = 0):
        self.delta = delta
        self.min_window = min_window
        self.buffer_size = buffer_size
        self.node_id = node_id
        self.detector = RiverADWIN(delta=delta)

        self.X_buffer: deque = deque(maxlen=buffer_size)
        self.y_buffer: deque = deque(maxlen=buffer_size)

        self.n_samples_seen: int = 0
        self.n_drifts_detected: int = 0
        self.drift_timestamps: List[float] = []
        self.recovery_times: List[float] = []
        self._drift_start: Optional[float] = None

    def update(self, y_true: int, y_pred: int, x: Optional[np.ndarray] = None) -> bool:
        """Update with one prediction. Returns True if drift detected."""
        error = float(y_true != y_pred)
        self.detector.update(error)
        self.n_samples_seen += 1

        if x is not None:
            self.X_buffer.append(x)
            self.y_buffer.append(y_true)

        if self.detector.drift_detected:
            self._on_drift()
            return True
        return False

    def _on_drift(self):
        self.n_drifts_detected += 1
        ts = time.time()
        self.drift_timestamps.append(ts)
        self._drift_start = ts
        logger.warning(f"[Node {self.node_id}] DRIFT DETECTED at sample {self.n_samples_seen} "
                        f"(drift #{self.n_drifts_detected}). Buffer: {len(self.X_buffer)} samples.")

    def mark_retrain_complete(self):
        if self._drift_start is not None:
            recovery_time = time.time() - self._drift_start
            self.recovery_times.append(recovery_time)
            logger.info(f"[Node {self.node_id}] Recovery in {recovery_time:.1f}s (target: <60s)")
            self._drift_start = None

    def get_retrain_data(self) -> tuple:
        """Return recent W1 window for incremental retraining (Algorithm 2, step 13)."""
        X = np.array(self.X_buffer)
        y = np.array(self.y_buffer, dtype=np.int64)
        half = len(X) // 2
        if half > 0:
            X, y = X[half:], y[half:]
        logger.info(f"[Node {self.node_id}] Retrain data: {len(X)} samples")
        return X, y

    def reset_window(self):
        """Reset ADWIN window after drift, keeping recent half of buffer."""
        half = len(self.X_buffer) // 2
        recent_X = list(self.X_buffer)[half:]
        recent_y = list(self.y_buffer)[half:]
        self.X_buffer.clear()
        self.y_buffer.clear()
        self.X_buffer.extend(recent_X)
        self.y_buffer.extend(recent_y)
        self.detector = RiverADWIN(delta=self.delta)

    def stats(self) -> Dict:
        return {
            "node_id": self.node_id, "n_samples_seen": self.n_samples_seen,
            "n_drifts_detected": self.n_drifts_detected, "buffer_size": len(self.X_buffer),
            "mean_recovery_s": round(np.mean(self.recovery_times), 1) if self.recovery_times else None,
            "std_recovery_s": round(np.std(self.recovery_times), 1) if len(self.recovery_times) > 1 else None,
            "drift_timestamps": self.drift_timestamps,
        }


class DriftMonitor:
    """Multi-node drift monitor — one ADWINDriftDetector per federated node."""

    def __init__(self, n_nodes: int = 3):
        self.n_nodes = n_nodes
        self.detectors = [ADWINDriftDetector(node_id=k) for k in range(n_nodes)]
        self.retrain_callbacks: List[Optional[Callable]] = [None] * n_nodes

    def register_retrain_callback(self, node_id: int, callback: Callable):
        self.retrain_callbacks[node_id] = callback

    def update_node(self, node_id: int, y_true: int, y_pred: int, x: Optional[np.ndarray] = None) -> bool:
        drift = self.detectors[node_id].update(y_true, y_pred, x)
        if drift:
            callback = self.retrain_callbacks[node_id]
            if callback is not None:
                logger.info(f"[Node {node_id}] Triggering retrain callback...")
                callback(node_id, self.detectors[node_id].get_retrain_data())
                self.detectors[node_id].reset_window()
                self.detectors[node_id].mark_retrain_complete()
        return drift

    def all_stats(self) -> List[Dict]:
        return [d.stats() for d in self.detectors]

    def inject_synthetic_drift(self, node_id: int, n_samples: int = 100, error_rate: float = 0.60):
        """Inject synthetic drift for testing (used in evaluation experiments)."""
        logger.info(f"[Node {node_id}] Injecting synthetic drift: {n_samples} samples @ error_rate={error_rate}")
        drifts = 0
        for _ in range(n_samples):
            y_true = 0
            y_pred = 1 if np.random.rand() < error_rate else 0
            if self.update_node(node_id, y_true, y_pred):
                drifts += 1
        logger.info(f"[Node {node_id}] Drift injection done. Detected: {drifts > 0}")
        return drifts > 0
