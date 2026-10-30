import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.schema import FEATURE_NAMES
from dashboard.live_capture import Flow, PacketRecord
from scripts.record_live_flows import append_flows, _flow_row
from scripts.train_live_model import load_live_flows


def synthetic_flow(source="192.168.1.42", destination="192.168.1.71"):
    packet = PacketRecord(
        timestamp=100.0,
        length=60,
        payload_length=0,
        src=source,
        dst=destination,
        src_port=40000,
        dst_port=443,
        protocol=6,
        header_length=20,
        flags={"syn"},
    )
    flow = Flow(
        key=((source, 40000), (destination, 443), 6),
        first_seen=100.0,
        last_seen=101.0,
        forward_endpoint=(source, 40000),
    )
    flow.add(packet)
    return flow


def test_recorder_row_uses_the_live_78_feature_schema():
    row = _flow_row(synthetic_flow(), "PortScan")

    assert list(row[name] for name in FEATURE_NAMES)
    assert set(FEATURE_NAMES).issubset(row)
    assert row["label"] == "PortScan"
    assert row["source_ip"] == "192.168.1.42"
    assert row["timestamp"].endswith("+00:00")


def test_recorder_appends_labelled_parquet_rows(tmp_path):
    output = tmp_path / "PortScan.parquet"
    first = _flow_row(synthetic_flow(), "PortScan")
    second = _flow_row(synthetic_flow(source="192.168.1.43"), "PortScan")

    assert append_flows([first], output) == 1
    assert append_flows([second], output) == 1
    frame = pd.read_parquet(output)
    assert len(frame) == 2
    assert list(frame[FEATURE_NAMES].columns) == FEATURE_NAMES
    assert set(frame["label"]) == {"PortScan"}


def test_training_loader_accepts_synthetic_multiple_classes(tmp_path):
    rows = []
    for label, offset in (("Benign", 0.0), ("PortScan", 1.0)):
        for index in range(2):
            row = {name: offset + index for name in FEATURE_NAMES}
            row["label"] = label
            rows.append(row)
    pd.DataFrame(rows).to_parquet(tmp_path / "synthetic.parquet", index=False)

    loaded = load_live_flows(tmp_path)

    assert len(loaded) == 4
    assert set(loaded["label"]) == {"Benign", "PortScan"}
    assert np.isfinite(loaded[FEATURE_NAMES].to_numpy()).all()
