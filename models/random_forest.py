"""Random Forest detector used for the separately evaluated ToN-IoT subset."""

from pathlib import Path
from typing import Optional

import joblib
from sklearn.ensemble import RandomForestClassifier

from config import MODEL_DIR, RANDOM_STATE


class RandomForestDetector:
    def __init__(self, n_estimators: int = 200, random_state: int = RANDOM_STATE):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def save(self, path: Optional[Path] = None):
        joblib.dump(self.model, path or MODEL_DIR / "random_forest_ton_iot.pkl")

    def load(self, path: Optional[Path] = None):
        self.model = joblib.load(path or MODEL_DIR / "random_forest_ton_iot.pkl")
        return self