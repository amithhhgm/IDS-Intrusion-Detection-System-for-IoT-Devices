"""Full-row CICIoT2023 CNN-LSTM experiment with memory-bounded windows."""

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import LABEL_MAP, MODEL_DIR, RESULT_DIR  # noqa: E402
from data.loader import load_ciciot2023  # noqa: E402
from data.preprocessing import fit_scaler, scale, split_dataset  # noqa: E402
from data.schema import FEATURE_NAMES  # noqa: E402
from models.cnn_lstm import CNNLSTM, CNNLSTMTrainer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("cnn_lstm_full")


def non_overlapping_windows(X, y, window_size=10):
    usable = (len(X) // window_size) * window_size
    if usable == 0:
        raise ValueError("Not enough rows to create one CNN-LSTM window")
    windows = X[:usable].reshape(-1, window_size, X.shape[1])
    labels = y[window_size - 1:usable:window_size]
    return windows.astype(np.float32), labels.astype(np.int64)


def main():
    started = time.time()
    frame = load_ciciot2023(max_rows_per_file=5000)
    train_df, val_df, test_df = split_dataset(frame)
    scaler = fit_scaler(train_df[FEATURE_NAMES].values)

    X_train = scale(train_df[FEATURE_NAMES].values, scaler)
    X_val = scale(val_df[FEATURE_NAMES].values, scaler)
    X_test = scale(test_df[FEATURE_NAMES].values, scaler)
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    y_val = val_df["label"].to_numpy(dtype=np.int64)
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    X_train, y_train = non_overlapping_windows(X_train, y_train)
    X_val, y_val = non_overlapping_windows(X_val, y_val)
    X_test, y_test = non_overlapping_windows(X_test, y_test)
    logger.info("Full-row non-overlapping windows: train=%s val=%s test=%s",
                X_train.shape, X_val.shape, X_test.shape)

    model = CNNLSTM(n_features=len(FEATURE_NAMES), window_size=10, num_classes=len(LABEL_MAP))
    trainer = CNNLSTMTrainer(model).train(
        X_train, y_train, X_val, y_val,
        epochs=3, batch_size=512, patience=2,
    )
    trainer.save(MODEL_DIR / "cnn_lstm_ciciot2023_full.pt")
    predictions = trainer.predict(X_test, batch_size=1024)
    report = classification_report(
        y_test, predictions, labels=list(range(len(LABEL_MAP))),
        target_names=[LABEL_MAP[i] for i in range(len(LABEL_MAP))],
        output_dict=True, zero_division=0,
    )
    result = {
        "dataset_rows": int(len(frame)),
        "window_strategy": "non_overlapping_stride_10",
        "window_sizes": {"train": len(y_train), "validation": len(y_val), "test": len(y_test)},
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "per_class": report,
        "history": trainer.history,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    path = RESULT_DIR / "cnn_lstm_ciciot2023_metrics.json"
    path.write_text(json.dumps(result, indent=2, default=str))
    logger.info("CNN-LSTM accuracy=%.4f macro_f1=%.4f weighted_f1=%.4f",
                result["accuracy"], result["macro_f1"], result["weighted_f1"])
    logger.info("Saved %s", path)


if __name__ == "__main__":
    main()