"""Streamlit dashboard authentication tests."""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashboard.app import verify_dashboard_password


def test_dashboard_password_requires_matching_hash():
    configured = hashlib.sha256(b"correct-password").hexdigest()

    assert verify_dashboard_password("correct-password", configured)
    assert not verify_dashboard_password("wrong-password", configured)
    assert not verify_dashboard_password("correct-password", None)
