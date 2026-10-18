"""Smoke-test FastAPI prediction/XAI and CEF output with a real CICIoT row."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.loader import load_ciciot2023  # noqa: E402
from data.schema import FEATURE_NAMES  # noqa: E402
from dashboard import api  # noqa: E402
from dashboard.siem import SIEMConnector  # noqa: E402


def main():
    api.load_models()
    frame = load_ciciot2023(max_rows_per_file=1)
    features = frame[FEATURE_NAMES].iloc[0].tolist()
    prediction = api.predict(api.PredictionRequest(features=features))
    explanation = api.explain(api.ExplainRequest(features=features, include_llm=False))

    with tempfile.TemporaryDirectory() as directory:
        connector = SIEMConnector(Path(directory) / "alerts.cef.log")
        siem_result = connector.send_alert(
            label=prediction.label,
            class_name=prediction.class_name,
            confidence=prediction.confidence,
            source_ip="192.168.1.10",
            dest_ip="10.0.0.2",
            shap_top_features=explanation["shap"]["top_features"],
        )
        cef_exists = Path(directory, "alerts.cef.log").read_text().startswith("CEF:0|")

    result = {
        "prediction": prediction.model_dump(),
        "explanation_keys": sorted(explanation.keys()),
        "shap_features": len(explanation["shap"]["top_features"]),
        "cef_valid": cef_exists and siem_result["cef"].startswith("CEF:0|"),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()