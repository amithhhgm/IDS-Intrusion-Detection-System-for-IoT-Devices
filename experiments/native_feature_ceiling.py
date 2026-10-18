"""Compare native CICIoT2023 features with the unified 78-feature baseline."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CICIOT_MAX_ROWS_PER_FILE, LABEL_MAP, RESULT_DIR  # noqa: E402
from data.loader import load_ciciot2023  # noqa: E402
from data.schema import CICIOT_COL_MAP  # noqa: E402
from models.lightgbm_model import LightGBMDetector  # noqa: E402


def load_native(max_rows_per_file=CICIOT_MAX_ROWS_PER_FILE):
    root = Path(__file__).resolve().parents[1] / "raw_data" / "ciciot2023" / "CSV"
    folder_labels = {
        "Benign_Final": 0, "DDoS-ACK_Fragmentation": 1, "DDoS-HTTP_Flood": 2,
        "DDoS-ICMP_Flood": 3, "DDoS-ICMP_Fragmentation": 4, "DDoS-PSHACK_FLOOD": 5,
        "DDoS-RSTFINFLOOD": 6, "DDoS-SlowLoris": 7, "DDoS-SYN_Flood": 8,
        "DDoS-SynonymousIP_Flood": 9, "DDoS-TCP_Flood": 10, "DDoS-UDP_Flood": 11,
        "DDoS-UDP_Fragmentation": 12, "DoS-HTTP_Flood": 13, "DoS-SYN_Flood": 14,
        "DoS-TCP_Flood": 15, "DoS-UDP_Flood": 16, "Mirai-greeth_flood": 17,
        "Mirai-greip_flood": 18, "Mirai-udpplain": 19, "Recon-HostDiscovery": 20,
        "Recon-OSScan": 21, "Recon-PingSweep": 22, "Recon-PortScan": 23,
        "BrowserHijacking": 24, "CommandInjection": 25, "SqlInjection": 26,
        "Uploading_Attack": 27, "XSS": 28, "DictionaryBruteForce": 29,
        "DNS_Spoofing": 30, "MITM-ArpSpoofing": 31, "Backdoor_Malware": 32,
        "VulnerabilityScan": 33,
    }
    frames = []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        label = folder_labels.get(folder.name)
        if label is None:
            continue
        for csv_file in sorted(folder.glob("*.csv")):
            chunk = pd.read_csv(csv_file, nrows=max_rows_per_file, low_memory=False)
            chunk["label"] = label
            frames.append(chunk)
    return pd.concat(frames, ignore_index=True)


def split_indices(y):
    indices = np.arange(len(y))
    train_val, test = train_test_split(indices, test_size=0.20, stratify=y, random_state=42)
    train, val = train_test_split(train_val, test_size=0.125, stratify=y[train_val], random_state=42)
    return train, val, test


def main():
    unified = load_ciciot2023(max_rows_per_file=CICIOT_MAX_ROWS_PER_FILE)
    native = load_native()
    if len(unified) != len(native):
        raise ValueError(f"Native/unified row mismatch: {len(native)} vs {len(unified)}")
    train_idx, val_idx, test_idx = split_indices(unified["label"].to_numpy())
    feature_names = [column for column in native.columns if column != "label"]
    raw = native[feature_names].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    imputer = SimpleImputer(strategy="median")
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(raw.iloc[train_idx])).astype(np.float32)
    X_val = scaler.transform(imputer.transform(raw.iloc[val_idx])).astype(np.float32)
    X_test = scaler.transform(imputer.transform(raw.iloc[test_idx])).astype(np.float32)
    y = unified["label"].to_numpy(dtype=np.int64)

    params = {
        "objective": "multiclass", "num_class": len(LABEL_MAP), "num_leaves": 127,
        "max_depth": 8, "learning_rate": 0.05, "n_estimators": 500,
        "feature_fraction": 0.80, "bagging_fraction": 0.80, "bagging_freq": 5,
        "class_weight": "balanced", "n_jobs": -1, "random_state": 42, "verbose": -1,
    }
    model = LightGBMDetector(params=params).train(X_train, y[train_idx], X_val, y[val_idx])
    predictions = model.predict(X_test)
    report = classification_report(
        y[test_idx], predictions, labels=list(range(len(LABEL_MAP))),
        target_names=[LABEL_MAP[i] for i in range(len(LABEL_MAP))],
        output_dict=True, zero_division=0,
    )
    result = {
        "native_feature_count": len(feature_names), "native_features": feature_names,
        "rows": len(native), "split_sizes": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "accuracy": float(np.mean(predictions == y[test_idx])),
        "macro_f1": float(f1_score(y[test_idx], predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y[test_idx], predictions, average="weighted", zero_division=0)),
        "baseline_unified_macro_f1": 0.678113038444406,
        "per_class": report,
    }
    (RESULT_DIR / "native_feature_ceiling.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: result[key] for key in ["native_feature_count", "accuracy", "macro_f1", "weighted_f1", "baseline_unified_macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()