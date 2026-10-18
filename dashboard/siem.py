"""
XAI-IDS: SIEM Integration
Formats alerts in Common Event Format (CEF) and streams to Elasticsearch.
"""

import json
import logging
import time
from datetime import datetime, timezone
from typing import Dict, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

CEF_VERSION = "0"
VENDOR      = "KSIT"
PRODUCT     = "XAI-IDS"
VERSION     = "1.0"


def format_cef(
    label: int,
    class_name: str,
    confidence: float,
    source_ip: str,
    dest_ip: str,
    shap_top_features: list,
    severity: int = 5,
    llm_summary: Optional[str] = None,
) -> str:
    """
    Format an alert as a Common Event Format (CEF) string.

    CEF Format:
    CEF:Version|Device Vendor|Device Product|Device Version|
    Signature ID|Name|Severity|Extension
    """
    signature_id = f"XAIIDS-{label:03d}"
    name = f"IoT Intrusion Detected: {class_name}"

    # Build extension key-value pairs
    ext_parts = [
        f"src={source_ip}",
        f"dst={dest_ip}",
        f"cat={class_name}",
        f"cs1Label=Confidence",
        f"cs1={confidence:.4f}",
        f"cs2Label=TopFeatures",
        f"cs2={','.join([f['name'] for f in shap_top_features[:3]])}",
        f"rt={int(time.time() * 1000)}",
    ]

    if llm_summary:
        # Escape special CEF characters
        safe_summary = llm_summary.replace("=", "\\=").replace("|", "\\|")[:400]
        ext_parts.append(f"msg={safe_summary}")

    extension = " ".join(ext_parts)

    cef_line = (
        f"CEF:{CEF_VERSION}|{VENDOR}|{PRODUCT}|{VERSION}|"
        f"{signature_id}|{name}|{severity}|{extension}"
    )
    return cef_line


def compute_cvss_score(label: int, confidence: float) -> float:
    """
    Estimate CVSS-like severity score (0-10) based on attack type and confidence.
    Used for PDF reporting and SIEM prioritisation.
    """
    from config import ATTACK_FAMILY

    base_scores = {
        "Normal":         0.0,
        "DDoS":           8.5,
        "DoS":             7.5,
        "Reconnaissance": 4.5,
        "Mirai Botnet":   9.0,
        "Brute Force":    6.5,
        "Web Attacks":    7.8,
        "IoT-Specific":   8.0,
    }

    family = "Normal"
    for fam, labels in ATTACK_FAMILY.items():
        if label in labels:
            family = fam
            break

    base = base_scores.get(family, 5.0)
    # Scale by confidence
    score = base * (0.5 + 0.5 * confidence)
    return round(min(10.0, score), 1)


class SIEMConnector:
    """
    Manages alert export to SIEM systems.
    Supports: file-based CEF log (for ELK Filebeat ingestion),
    direct Elasticsearch REST API (optional).
    """

    def __init__(
        self,
        log_path: Optional[Path] = None,
        elasticsearch_url: Optional[str] = None,
        index_name: str = "xai-ids-alerts",
    ):
        from config import RESULT_DIR
        self.log_path = log_path or RESULT_DIR / "siem_alerts.cef.log"
        self.es_url = elasticsearch_url
        self.index_name = index_name
        self.alert_count = 0

    def send_alert(
        self,
        label: int,
        class_name: str,
        confidence: float,
        source_ip: str,
        dest_ip: str,
        shap_top_features: list,
        llm_summary: Optional[str] = None,
    ) -> Dict:
        """Send an alert to configured SIEM destinations."""
        severity_num = int(min(10, confidence * 10))
        cvss = compute_cvss_score(label, confidence)

        cef_line = format_cef(
            label, class_name, confidence, source_ip, dest_ip,
            shap_top_features, severity=severity_num, llm_summary=llm_summary
        )

        # Write to CEF log file (Filebeat/Logstash tails this)
        with open(self.log_path, "a") as f:
            f.write(cef_line + "\n")

        # Optionally send to Elasticsearch directly
        if self.es_url:
            self._send_to_elasticsearch({
                "@timestamp": datetime.now(timezone.utc).isoformat(),
                "label": label,
                "class_name": class_name,
                "confidence": confidence,
                "source_ip": source_ip,
                "dest_ip": dest_ip,
                "cvss_score": cvss,
                "top_features": [f["name"] for f in shap_top_features[:5]],
                "llm_summary": llm_summary,
                "cef": cef_line,
            })

        self.alert_count += 1
        logger.info(f"Alert #{self.alert_count} sent to SIEM: {class_name} "
                    f"(CVSS={cvss}, conf={confidence:.1%})")

        return {"cef": cef_line, "cvss_score": cvss}

    def _send_to_elasticsearch(self, doc: Dict):
        """POST document to Elasticsearch index."""
        try:
            import requests
            resp = requests.post(
                f"{self.es_url}/{self.index_name}/_doc",
                json=doc,
                timeout=2.0,
            )
            if resp.status_code not in (200, 201):
                logger.warning(f"Elasticsearch write failed: {resp.status_code}")
        except Exception as e:
            logger.warning(f"Elasticsearch unreachable: {e}")

    def get_stats(self) -> Dict:
        return {
            "total_alerts_sent": self.alert_count,
            "log_path": str(self.log_path),
            "elasticsearch": self.es_url or "not configured",
        }
