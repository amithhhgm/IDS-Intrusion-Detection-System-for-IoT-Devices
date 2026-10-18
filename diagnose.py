"""Generate confusion-pair diagnostics from a saved model."""

import argparse
import json

from config import LABEL_MAP, REPORT_DIR, RESULT_DIR
from data.loader import load_dataset
from data.preprocessing import load_scaler, prepare_test_data, split_dataset
from models.lightgbm_model import LightGBMDetector
from sklearn.metrics import confusion_matrix


def main():
    parser = argparse.ArgumentParser(description="Diagnose saved-model class confusions")
    parser.add_argument("--dataset", default="ciciot2023")
    parser.add_argument("--max-rows-per-file", type=int, default=5000)
    args = parser.parse_args()

    frame = load_dataset(args.dataset, max_rows_per_file=args.max_rows_per_file)
    _, _, test_frame = split_dataset(frame)
    scaler = load_scaler()
    model = LightGBMDetector().load()
    features, labels = prepare_test_data(test_frame, scaler)
    predictions = model.predict(features)
    class_ids = sorted(set(labels) | set(predictions))
    matrix = confusion_matrix(labels, predictions, labels=class_ids)
    pairs = []
    for row, true_id in enumerate(class_ids):
        for column, predicted_id in enumerate(class_ids):
            if true_id != predicted_id and matrix[row, column] > 0:
                pairs.append({
                    "true_class": LABEL_MAP.get(int(true_id), str(true_id)),
                    "predicted_class": LABEL_MAP.get(int(predicted_id), str(predicted_id)),
                    "count": int(matrix[row, column]),
                })
    pairs.sort(key=lambda item: item["count"], reverse=True)
    RESULT_DIR.joinpath("confusion_pairs.json").write_text(json.dumps(pairs, indent=2))
    REPORT_DIR.joinpath("confusion_pairs.txt").write_text(
        "True class -> predicted class | count\n" +
        "\n".join(f"{p['true_class']} -> {p['predicted_class']} | {p['count']}" for p in pairs[:30]) + "\n"
    )
    print(json.dumps(pairs[:15], indent=2))


if __name__ == "__main__":
    main()