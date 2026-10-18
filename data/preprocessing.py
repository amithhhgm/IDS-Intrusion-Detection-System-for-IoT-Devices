"""XAI-IDS: Preprocessing — SMOTE-ENN, scaling, windowing, non-IID split."""

import numpy as np
import pandas as pd
import joblib
import logging
from pathlib import Path
from typing import Tuple, List, Optional

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler

from data.schema import FEATURE_NAMES
from config import (
    LABEL_COL, WINDOW_SIZE, N_FOLDS, SMOTE_K_NEIGHBORS,
    ENN_N_NEIGHBORS, RANDOM_STATE, MODEL_DIR
)

logger = logging.getLogger(__name__)


# ── Splitting ─────────────────────────────────────────────────────

def split_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 80/10/10 split. SMOTE-ENN applied only inside training folds elsewhere."""
    X = df[FEATURE_NAMES].values
    y = df[LABEL_COL].values

    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.125, stratify=y_tv, random_state=RANDOM_STATE
    )

    train_df = pd.DataFrame(X_train, columns=FEATURE_NAMES); train_df[LABEL_COL] = y_train
    val_df   = pd.DataFrame(X_val,   columns=FEATURE_NAMES); val_df[LABEL_COL]   = y_val
    test_df  = pd.DataFrame(X_test,  columns=FEATURE_NAMES); test_df[LABEL_COL]  = y_test

    logger.info(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    return train_df, val_df, test_df


def get_kfold_splits(df: pd.DataFrame, n_folds: int = N_FOLDS):
    """Stratified K-fold generator."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    X = df[FEATURE_NAMES].values
    y = df[LABEL_COL].values
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        logger.info(f"Fold {fold+1}/{n_folds}: train={len(train_idx)}, val={len(val_idx)}")
        yield fold, train_idx, val_idx


# ── SMOTE-ENN ─────────────────────────────────────────────────────

def apply_smote_enn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sampling_strategy: str = "not majority",
    min_class_size: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    SMOTE-ENN hybrid resampling — MUST only be called on training data.
    SMOTE oversamples minority classes; ENN cleans borderline samples from both classes.

    Classes with fewer than `min_class_size` samples cannot be used by SMOTE
    (there is nothing to interpolate between — SMOTE draws a synthetic point
    between a real sample and one of its same-class neighbours, which requires
    at least 2 real samples in that class). These ultra-rare classes are set
    aside, SMOTE-ENN runs on the remaining classes, and the set-aside samples
    are concatenated back in unchanged afterward so no data is silently dropped.
    """
    from imblearn.combine import SMOTEENN
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import EditedNearestNeighbours

    logger.info(f"Before SMOTE-ENN: {X_train.shape}, "
                f"dist={dict(zip(*np.unique(y_train, return_counts=True)))}")

    class_counts = np.bincount(y_train)
    tiny_classes = np.where((class_counts > 0) & (class_counts < min_class_size))[0]

    X_tiny, y_tiny = None, None
    if len(tiny_classes) > 0:
        logger.warning(
            f"Classes with < {min_class_size} samples cannot be used by SMOTE "
            f"(no pair to interpolate between): "
            f"{dict((int(c), int(class_counts[c])) for c in tiny_classes)}. "
            f"These samples are kept as-is and excluded from resampling."
        )
        tiny_mask = np.isin(y_train, tiny_classes)
        X_tiny, y_tiny = X_train[tiny_mask], y_train[tiny_mask]
        X_train, y_train = X_train[~tiny_mask], y_train[~tiny_mask]

        if len(np.unique(y_train)) < 2:
            logger.warning("Fewer than 2 usable classes remain after removing "
                            "tiny classes — skipping SMOTE-ENN entirely.")
            X_out = np.vstack([X_train, X_tiny]) if len(X_train) else X_tiny
            y_out = np.concatenate([y_train, y_tiny]) if len(y_train) else y_tiny
            return X_out, y_out

    class_counts = np.bincount(y_train)
    min_samples = class_counts[class_counts > 0].min()
    k = min(SMOTE_K_NEIGHBORS, max(1, min_samples - 1))

    smote = SMOTE(k_neighbors=k, sampling_strategy=sampling_strategy, random_state=RANDOM_STATE)
    enn = EditedNearestNeighbours(n_neighbors=ENN_N_NEIGHBORS, sampling_strategy="all")
    smote_enn = SMOTEENN(smote=smote, enn=enn, random_state=RANDOM_STATE)

    try:
        X_res, y_res = smote_enn.fit_resample(X_train, y_train)
    except Exception as e:
        logger.warning(f"SMOTE-ENN failed ({e}), falling back to SMOTE only")
        X_res, y_res = smote.fit_resample(X_train, y_train)

    if X_tiny is not None and len(X_tiny) > 0:
        X_res = np.vstack([X_res, X_tiny])
        y_res = np.concatenate([y_res, y_tiny])

    logger.info(f"After SMOTE-ENN: {X_res.shape}, "
                f"dist={dict(zip(*np.unique(y_res, return_counts=True)))}")
    return X_res, y_res


# ── Normalisation ─────────────────────────────────────────────────

class FeaturePreprocessor:
    """Leakage-safe numeric cleaning, median imputation, and scaling."""

    def __init__(self):
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_names = list(FEATURE_NAMES)
        self.invalid_counts = {}
        self.constant_features = []

    @staticmethod
    def _coerce(X: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(X, columns=FEATURE_NAMES)
        frame = frame.loc[:, ~frame.columns.duplicated()]
        for feature in FEATURE_NAMES:
            if feature not in frame.columns:
                frame[feature] = np.nan
        frame = frame[FEATURE_NAMES]
        for feature in FEATURE_NAMES:
            frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
        return frame.to_numpy(dtype=np.float64)

    def fit(self, X_train: np.ndarray) -> "FeaturePreprocessor":
        values = self._coerce(X_train)
        self.invalid_counts = {
            "nan": int(np.isnan(values).sum()),
            "positive_infinity": int(np.isposinf(values).sum()),
            "negative_infinity": int(np.isneginf(values).sum()),
        }
        values = np.where(np.isfinite(values), values, np.nan)
        values = np.clip(values, -np.finfo(np.float32).max, np.finfo(np.float32).max)
        imputed = self.imputer.fit_transform(values)
        self.constant_features = [
            FEATURE_NAMES[i] for i, (low, high) in enumerate(
                zip(np.nanmin(imputed, axis=0), np.nanmax(imputed, axis=0))
            ) if low == high
        ]
        self.scaler.fit(imputed)
        logger.info("Invalid training values: %s", self.invalid_counts)
        if self.constant_features:
            logger.info("Constant features retained and scaled to zero: %s", self.constant_features)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        values = self._coerce(X)
        values = np.where(np.isfinite(values), values, np.nan)
        values = np.clip(values, -np.finfo(np.float32).max, np.finfo(np.float32).max)
        transformed = self.scaler.transform(self.imputer.transform(values)).astype(np.float32)
        if not np.isfinite(transformed).all():
            raise ValueError("Preprocessing produced non-finite values")
        return np.clip(transformed, 0.0, 1.0)


def fit_scaler(X_train: np.ndarray) -> FeaturePreprocessor:
    """Fit all feature cleaning statistics on training data only."""
    return FeaturePreprocessor().fit(X_train)


def scale(X: np.ndarray, scaler: FeaturePreprocessor) -> np.ndarray:
    return scaler.transform(X)


def save_scaler(scaler: MinMaxScaler, path: Optional[Path] = None):
    path = path or MODEL_DIR / "scaler.pkl"
    joblib.dump(scaler, path)
    logger.info(f"Scaler saved to {path}")


def load_scaler(path: Optional[Path] = None) -> FeaturePreprocessor:
    path = path or MODEL_DIR / "scaler.pkl"
    scaler = joblib.load(path)
    logger.info(f"Scaler loaded from {path}")
    return scaler


# ── Sliding Windows (CNN-LSTM) ────────────────────────────────────

def create_windows(
    X: np.ndarray, y: np.ndarray, window_size: int = WINDOW_SIZE
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sliding window sequences: W_t = {x_{t-W+1},...,x_t}.
    Label = label of the last (most recent) packet in the window.
    """
    N, F = X.shape
    if N < window_size:
        raise ValueError(f"N={N} < window_size={window_size}")

    n_windows = N - window_size + 1
    X_win = np.zeros((n_windows, window_size, F), dtype=np.float32)
    y_win = np.zeros(n_windows, dtype=np.int64)

    for i in range(n_windows):
        X_win[i] = X[i: i + window_size]
        y_win[i] = y[i + window_size - 1]

    logger.info(f"Windows created: {X_win.shape} from X={X.shape}")
    return X_win, y_win


def prepare_lgbm_data(
    df_train: pd.DataFrame, df_val: pd.DataFrame, apply_smote: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, MinMaxScaler]:
    """Full preprocessing for LightGBM (flat per-packet)."""
    X_tr = df_train[FEATURE_NAMES].values
    y_tr = df_train[LABEL_COL].values.astype(np.int64)
    X_va = df_val[FEATURE_NAMES].values
    y_va = df_val[LABEL_COL].values.astype(np.int64)

    scaler = fit_scaler(X_tr)
    X_tr = scale(X_tr, scaler)
    X_va = scale(X_va, scaler)

    if apply_smote:
        X_tr, y_tr = apply_smote_enn(X_tr, y_tr)

    return X_tr, y_tr, X_va, y_va, scaler


def prepare_cnn_lstm_data(
    df_train: pd.DataFrame, df_val: pd.DataFrame, scaler: MinMaxScaler,
    window_size: int = WINDOW_SIZE, apply_smote: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full preprocessing for CNN-LSTM (sequence windows)."""
    X_tr = scale(df_train[FEATURE_NAMES].values, scaler)
    y_tr = df_train[LABEL_COL].values.astype(np.int64)
    X_va = scale(df_val[FEATURE_NAMES].values, scaler)
    y_va = df_val[LABEL_COL].values.astype(np.int64)

    if apply_smote:
        X_tr, y_tr = apply_smote_enn(X_tr, y_tr)

    X_tr_win, y_tr_win = create_windows(X_tr, y_tr, window_size)
    X_va_win, y_va_win = create_windows(X_va, y_va, window_size)
    return X_tr_win, y_tr_win, X_va_win, y_va_win


def prepare_test_data(df_test: pd.DataFrame, scaler: MinMaxScaler) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare test data — never apply SMOTE to test."""
    X = scale(df_test[FEATURE_NAMES].values, scaler)
    y = df_test[LABEL_COL].values.astype(np.int64)
    return X, y


def prepare_test_windows(
    df_test: pd.DataFrame, scaler: MinMaxScaler, window_size: int = WINDOW_SIZE
) -> Tuple[np.ndarray, np.ndarray]:
    X, y = prepare_test_data(df_test, scaler)
    return create_windows(X, y, window_size)


# ── Dirichlet Non-IID Federation Split ───────────────────────────

def dirichlet_split(
    X: np.ndarray, y: np.ndarray, n_clients: int,
    alpha: float = 0.5, seed: int = RANDOM_STATE
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Split data across K clients using Dirichlet distribution.
    alpha=0.5 -> heterogeneous (non-IID). Lower alpha = more skewed.
    """
    if n_clients < 1:
        raise ValueError("n_clients must be at least 1")
    if alpha <= 0:
        raise ValueError("alpha must be greater than 0")
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of samples")

    rng = np.random.RandomState(seed)
    class_indices = {c: np.flatnonzero(y == c) for c in np.unique(y)}
    client_indices = [[] for _ in range(n_clients)]

    for idx in class_indices.values():
        if len(idx) == 0:
            continue
        rng.shuffle(idx)
        proportions = rng.dirichlet(alpha=np.repeat(alpha, n_clients))
        counts = rng.multinomial(len(idx), proportions)

        start = 0
        for k in range(n_clients):
            end = start + counts[k]
            client_indices[k].extend(idx[start:end].tolist())
            start = end

    clients = []
    for k in range(n_clients):
        idx = np.array(client_indices[k])
        rng.shuffle(idx)
        clients.append((X[idx], y[idx]))
        logger.info(f"Client {k}: {len(idx)} samples, "
                    f"classes={dict(zip(*np.unique(y[idx], return_counts=True)))}")

    return clients
