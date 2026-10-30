import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import LABEL_MAP
from dashboard.replay import REPLAY_FOLDERS, iter_replay_rows, make_replay_alert
from data.schema import CICIOT_FOLDER_LABEL_MAP, FEATURE_NAMES


def _write_replay_fixture(root: Path) -> None:
    for index, folder in enumerate(REPLAY_FOLDERS):
        destination = root / "CSV" / folder
        destination.mkdir(parents=True)
        frame = pd.DataFrame(
            np.arange(20 * len(FEATURE_NAMES), dtype=np.float32).reshape(
                20, len(FEATURE_NAMES)
            ),
            columns=FEATURE_NAMES,
        )
        frame.to_csv(destination / "fixture.csv", index=False)


def test_each_requested_replay_class_has_held_out_rows(tmp_path):
    _write_replay_fixture(tmp_path)

    for folder in REPLAY_FOLDERS:
        rows = list(iter_replay_rows(tmp_path, folder, max_rows=1))
        assert len(rows) == 1
        assert rows[0]["ground_truth_class"] == LABEL_MAP[
            CICIOT_FOLDER_LABEL_MAP[folder]
        ]
        assert rows[0]["features"].shape == (78,)


def test_replay_alert_retains_ground_truth_and_sequence(tmp_path):
    _write_replay_fixture(tmp_path)
    row = next(iter_replay_rows(tmp_path, "XSS", max_rows=1))

    alert = make_replay_alert(row, sequence=7)

    assert alert["replay"] is True
    assert alert["traffic_label"] == "Replay"
    assert alert["ground_truth_class"] == "XSS"
    assert alert["replay_sequence"] == 7


def test_each_replay_class_supports_shap_explanation_contract(tmp_path):
    _write_replay_fixture(tmp_path)

    class FakeShap:
        def explain_local(self, features, class_idx):
            assert features.shape == (78,)
            return {
                "class_idx": class_idx,
                "top_features": [{"name": "flow_duration", "shap_value": 0.1}],
            }

    for folder in REPLAY_FOLDERS:
        row = next(iter_replay_rows(tmp_path, folder, max_rows=1))
        result = FakeShap().explain_local(
            row["features"], class_idx=row["ground_truth_label"]
        )
        assert result["top_features"], folder
