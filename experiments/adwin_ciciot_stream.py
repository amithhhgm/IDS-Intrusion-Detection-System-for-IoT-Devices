"""Evaluate ADWIN on real CICIoT2023 rows arranged as attack transitions."""

import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RESULT_DIR  # noqa: E402
from data.loader import load_ciciot2023  # noqa: E402
from drift.adwin import ADWINDriftDetector  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("adwin_ciciot")


def main():
    frame = load_ciciot2023(max_rows_per_file=5000)
    transition_classes = [0, 8, 9, 10, 14, 15, 16]
    block_size = 1000
    blocks = []
    for class_id in transition_classes:
        labels = frame.loc[frame["label"] == class_id, "label"].to_numpy()
        if len(labels) < block_size:
            raise ValueError(f"Class {class_id} has only {len(labels)} rows")
        blocks.append(labels[:block_size])
    stream = np.concatenate(blocks)
    transition_points = [index * block_size for index in range(1, len(blocks))]

    detector = ADWINDriftDetector(node_id=0)
    detected_samples = []
    stable_false_alarms = 0
    deployed_class = int(stream[0])
    for index, true_label in enumerate(stream):
        # Simulate a deployed classifier that is correct until a new attack type appears,
        # then remains stale until the drift monitor triggers retraining.
        prediction = deployed_class
        drift = detector.update(int(true_label), prediction)
        if drift:
            detected_samples.append(index)
            if not any(abs(index - point) <= 300 for point in transition_points):
                stable_false_alarms += 1
            deployed_class = int(true_label)
            detector.reset_window()
        elif true_label != deployed_class:
            # Keep the model stale until ADWIN detects the sustained error shift.
            pass

    delays = []
    for transition in transition_points:
        later = [sample - transition for sample in detected_samples if sample >= transition]
        if later:
            delays.append(min(later))

    result = {
        "dataset_rows_available": int(len(frame)),
        "stream_rows": int(len(stream)),
        "transition_classes": transition_classes,
        "block_size": block_size,
        "transition_points": transition_points,
        "detected_samples": detected_samples,
        "detected_transition_count": len(delays),
        "transition_count": len(transition_points),
        "detection_delays": delays,
        "mean_detection_delay": float(np.mean(delays)) if delays else None,
        "stable_false_alarms": stable_false_alarms,
        "adwin_stats": detector.stats(),
    }
    path = RESULT_DIR / "adwin_ciciot_stream.json"
    path.write_text(json.dumps(result, indent=2))
    logger.info("Detected %d/%d transitions; mean delay=%s; stable false alarms=%d",
                len(delays), len(transition_points), result["mean_detection_delay"], stable_false_alarms)
    logger.info("Saved %s", path)


if __name__ == "__main__":
    main()