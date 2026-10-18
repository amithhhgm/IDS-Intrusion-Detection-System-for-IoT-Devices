"""XAI-IDS: Dataset Loader — CICIOT2023, ToN-IoT, NSL-KDD -> unified schema."""

import pandas as pd
import logging
from pathlib import Path
from typing import Optional

from data.schema import (
    FEATURE_NAMES, CICIOT_COL_MAP, CICIOT_FOLDER_LABEL_MAP, NSLKDD_COL_MAP,
    TONIOT_COL_MAP, TONIOT_NETWORK_COL_MAP, NSLKDD_LABEL_MAP, TONIOT_LABEL_MAP
)
from config import DATA_DIR, LABEL_COL, CICIOT_MAX_ROWS_PER_FILE

logger = logging.getLogger(__name__)


def _unify_schema(df: pd.DataFrame, col_map: dict, label_map: Optional[dict] = None) -> pd.DataFrame:
    df = df.loc[:, ~df.columns.duplicated()]
    rename = {k: v for k, v in col_map.items() if k in df.columns}
    df = df.rename(columns=rename)
    df = df.loc[:, ~df.columns.duplicated()]
    if label_map and LABEL_COL in df.columns:
        if pd.api.types.is_numeric_dtype(df[LABEL_COL]):
            df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce").fillna(0).astype(int)
        else:
            labels = df[LABEL_COL].astype(str).str.lower().str.strip()
            df[LABEL_COL] = labels.map(label_map).fillna(0).astype(int)
    for feat in FEATURE_NAMES:
        if feat not in df.columns:
            df[feat] = 0.0
    cols = FEATURE_NAMES + ([LABEL_COL] if LABEL_COL in df.columns else [])
    return df[cols].copy()


def load_ciciot2023(
    data_path: Optional[Path] = None,
    max_rows_per_file: Optional[int] = CICIOT_MAX_ROWS_PER_FILE,
) -> pd.DataFrame:
    """
    Load real CICIOT2023 dataset.

    The official release has NO label column inside the CSVs — instead,
    files are organised into one folder per attack type:
        raw_data/ciciot2023/CSV/DDoS-SYN_Flood/*.csv
        raw_data/ciciot2023/CSV/Benign_Final/*.csv
        ... (34 folders total)

    The label is derived from the folder name via CICIOT_FOLDER_LABEL_MAP.

    Args:
        max_rows_per_file: caps rows read per CSV to keep total memory
            usage safe on laptops. Full CICIOT2023 is 8-15GB raw; set to
            None to read every row (requires ~16GB+ free RAM).
    """
    path = data_path or DATA_DIR / "ciciot2023"

    # Real structure: raw_data/ciciot2023/CSV/<AttackFolder>/*.csv
    csv_root = path / "CSV"
    if not csv_root.exists():
        # Fallback: some extractions place folders directly under ciciot2023/
        csv_root = path

    if not csv_root.exists():
        raise FileNotFoundError(
            f"CICIOT2023 not found at {path}\n"
            "Download: https://www.unb.ca/cic/datasets/iotdataset-2023.html\n"
            "Expected structure: raw_data/ciciot2023/CSV/<AttackType>/*.csv"
        )

    attack_folders = sorted([d for d in csv_root.iterdir() if d.is_dir()])
    if not attack_folders:
        raise FileNotFoundError(
            f"No attack-type folders found under {csv_root}. "
            "Expected one subfolder per attack type (e.g. DDoS-SYN_Flood/), "
            "each containing *.csv files."
        )

    logger.info(f"Found {len(attack_folders)} folders under {csv_root}")
    if max_rows_per_file:
        logger.info(f"Capping at {max_rows_per_file:,} rows/file for memory safety "
                    f"(pass max_rows_per_file=None to load everything)")

    dfs = []
    skipped_folders = []

    for folder in attack_folders:
        label_id = CICIOT_FOLDER_LABEL_MAP.get(folder.name)
        if label_id is None:
            skipped_folders.append(folder.name)
            continue

        csv_files = sorted(folder.glob("*.csv"))
        if not csv_files:
            continue

        folder_rows = 0
        for f in csv_files:
            try:
                if max_rows_per_file:
                    chunk = pd.read_csv(f, nrows=max_rows_per_file, low_memory=False)
                else:
                    chunk = pd.read_csv(f, low_memory=False)
                chunk[LABEL_COL] = label_id
                dfs.append(chunk)
                folder_rows += len(chunk)
            except Exception as e:
                logger.warning(f"  Failed to read {f.name}: {e}")

        logger.info(f"  {folder.name:30s} -> label {label_id:2d}  "
                    f"({len(csv_files)} files, {folder_rows:,} rows)")

    if skipped_folders:
        logger.warning(f"Skipped {len(skipped_folders)} unrecognised folder(s): {skipped_folders}")

    if not dfs:
        raise FileNotFoundError(
            f"No usable CSV data found under {csv_root}. Check that folder names "
            f"match the official CICIOT2023 taxonomy."
        )

    df = pd.concat(dfs, ignore_index=True)
    logger.info(f"CICIOT2023 combined raw shape: {df.shape}")

    # Label is already assigned as an int (from folder), so no label_map needed here.
    df = _unify_schema(df, CICIOT_COL_MAP)
    logger.info(f"CICIOT2023 unified shape: {df.shape}")
    logger.info(f"Class distribution:\n{df[LABEL_COL].value_counts().sort_index()}")
    return df


def load_ton_iot(
    data_path: Optional[Path] = None,
    target_column: str = LABEL_COL,
    network_only: bool = False,
) -> pd.DataFrame:
    path = data_path or DATA_DIR / "ton_iot"
    if not path.exists():
        raise FileNotFoundError(
            f"ToN-IoT not found at {path}\n"
            "Download: https://research.unsw.edu.au/projects/toniot-datasets\n"
            "Place CSVs in raw_data/ton_iot/"
        )
    csv_files = list(path.glob("*.csv")) + list(path.glob("*.CSV"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files in {path}")

    logger.info(f"Loading {len(csv_files)} ToN-IoT files...")
    dfs = []
    for csv_file in sorted(csv_files):
        frame = pd.read_csv(csv_file, low_memory=False)
        if network_only and "src_bytes" not in frame.columns:
            continue
        if "label" not in frame.columns:
            for possible in ["Label", "type", "Type"]:
                if possible in frame.columns:
                    frame = frame.rename(columns={possible: LABEL_COL})
                    break
        if "proto" in frame.columns:
            frame["proto"] = frame["proto"].map({"tcp": 0, "udp": 1, "icmp": 2}).fillna(3)
        if "service" in frame.columns:
            service_codes = {name: index for index, name in enumerate(sorted(frame["service"].dropna().unique()))}
            frame["service"] = frame["service"].map(service_codes).fillna(-1)
        if "conn_state" in frame.columns:
            state_codes = {name: index for index, name in enumerate(sorted(frame["conn_state"].dropna().unique()))}
            frame["conn_state"] = frame["conn_state"].map(state_codes).fillna(-1)
        if "motion_status" in frame.columns:
            frame["motion_status"] = pd.to_numeric(frame["motion_status"], errors="coerce")
        if "light_status" in frame.columns:
            frame["light_status"] = (
                frame["light_status"].astype(str).str.lower().str.strip()
                .map({"on": 1, "off": 0, "1": 1, "0": 0})
            )
        if target_column == "type":
            if "type" not in frame.columns:
                continue
            type_ids = {
                name: index for index, name in enumerate([
                    "normal", "backdoor", "ddos", "dos", "injection",
                    "mitm", "password", "ransomware", "scanning", "xss",
                ])
            }
            frame[LABEL_COL] = frame["type"].astype(str).str.lower().str.strip().map(type_ids)
        col_map = TONIOT_NETWORK_COL_MAP if "src_bytes" in frame.columns else TONIOT_COL_MAP
        dfs.append(_unify_schema(frame, col_map, TONIOT_LABEL_MAP))

    if not dfs:
        raise FileNotFoundError("No ToN-IoT files matched the requested target/schema")
    df = pd.concat(dfs, ignore_index=True)
    logger.info(f"ToN-IoT unified shape: {df.shape}")
    logger.info(f"ToN-IoT class distribution:\n{df[LABEL_COL].value_counts().sort_index()}")
    return df


def load_nsl_kdd(data_path: Optional[Path] = None) -> pd.DataFrame:
    path = data_path or DATA_DIR / "nsl_kdd"
    if not path.exists():
        raise FileNotFoundError(
            f"NSL-KDD not found at {path}\n"
            "Download: https://www.unb.ca/cic/datasets/nsl.html\n"
            "Place KDDTrain+.txt / KDDTest+.txt in raw_data/nsl_kdd/"
        )
    kdd_cols = [
        "duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
        "wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised",
        "root_shell","su_attempted","num_root","num_file_creations","num_shells",
        "num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count",
        "srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate",
        "same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count",
        "dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
        "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate",
        "label","difficulty"
    ]
    dfs = []
    for fname in ["KDDTrain+.txt", "KDDTest+.txt", "KDDTrain+_20Percent.txt"]:
        fpath = path / fname
        if fpath.exists():
            dfs.append(pd.read_csv(fpath, header=None, names=kdd_cols))
    if not dfs:
        for f in list(path.glob("*.txt")) + list(path.glob("*.csv")):
            try:
                dfs.append(pd.read_csv(f, header=None, names=kdd_cols))
            except Exception:
                dfs.append(pd.read_csv(f, low_memory=False))
    if not dfs:
        raise FileNotFoundError(f"No data files in {path}")

    df = pd.concat(dfs, ignore_index=True)
    logger.info(f"NSL-KDD raw shape: {df.shape}")

    if "protocol_type" in df.columns:
        proto_map = {"tcp": 0, "udp": 1, "icmp": 2}
        df["protocol_type"] = df["protocol_type"].map(proto_map).fillna(3)
        NSLKDD_COL_MAP["protocol_type"] = "protocol_type"

    df = _unify_schema(df, NSLKDD_COL_MAP, NSLKDD_LABEL_MAP)
    logger.info(f"NSL-KDD unified shape: {df.shape}")
    return df


def load_dataset(name: str, data_path: Optional[Path] = None, **kwargs) -> pd.DataFrame:
    loaders = {"ciciot2023": load_ciciot2023, "ton_iot": load_ton_iot, "nsl_kdd": load_nsl_kdd}
    if name not in loaders:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(loaders.keys())}")
    return loaders[name](data_path, **kwargs)


def load_all_datasets() -> dict:
    results = {}
    for name in ["ciciot2023", "ton_iot", "nsl_kdd"]:
        try:
            results[name] = load_dataset(name)
            logger.info(f"OK {name}: {results[name].shape}")
        except FileNotFoundError as e:
            logger.warning(f"MISSING {name}: {e}")
    return results


def get_class_distribution(df: pd.DataFrame) -> dict:
    from config import LABEL_MAP
    dist = df[LABEL_COL].value_counts().to_dict()
    return {LABEL_MAP.get(k, str(k)): v for k, v in dist.items()}
