"""Streamlit dashboard authentication tests."""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashboard.app import login_attempts_locked_out, verify_dashboard_password


def test_dashboard_password_requires_matching_hash():
    configured = hashlib.sha256(b"correct-password").hexdigest()

    assert verify_dashboard_password("correct-password", configured)
    assert not verify_dashboard_password("wrong-password", configured)
    assert not verify_dashboard_password("correct-password", None)


def test_login_attempts_enforce_five_failures_per_five_minutes():
    failures = [100.0, 110.0, 120.0, 130.0, 140.0]
    assert login_attempts_locked_out(failures, now=200.0)
    assert not login_attempts_locked_out(failures, now=441.0)
    assert failures == []
