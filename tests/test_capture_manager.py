from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FakeCapture:
    def __init__(self):
        self.running = False
        self.error = None
        self.starts = 0
        self.stops = 0
        self.events = []

    def start(self):
        self.starts += 1
        self.running = True

    def stop(self):
        self.stops += 1
        self.running = False

    def poll_rule_alerts(self):
        events, self.events = self.events, []
        return events


def test_two_sessions_share_one_capture_and_store_a_rule_alert_once(tmp_path):
    from dashboard.capture_manager import (
        acquire_shared_capture,
        release_shared_capture,
    )

    created = []

    def factory():
        capture = FakeCapture()
        created.append(capture)
        return capture

    session_one = acquire_shared_capture(
        "test-interface-one", ("same-config",), "session-one", factory
    )
    session_two = acquire_shared_capture(
        "test-interface-one", ("same-config",), "session-two", factory
    )
    alert = {
        "alert_id": "shared-rule-alert",
        "timestamp": "12:00:00",
        "source_ip": "192.0.2.10",
        "dest_ip": "192.0.2.20",
        "label": -2,
        "class_name": "Possible port scan (rule-based)",
        "confidence": None,
        "rule_alert": True,
    }
    session_one.events.append(alert)

    assert session_one is session_two
    assert len(created) == 1
    assert session_one.starts == 1
    events = session_one.poll_rule_alerts()
    assert events == [alert]
    from dashboard.production import load_alerts, persist_alert

    for event in events:
        persist_alert(event, tmp_path / "alerts.sqlite")
    assert session_two.poll_rule_alerts() == []
    assert [item["alert_id"] for item in load_alerts(tmp_path / "alerts.sqlite")] == [
        "shared-rule-alert"
    ]

    release_shared_capture("test-interface-one", "session-one")
    assert session_one.stops == 0
    release_shared_capture("test-interface-one", "session-two")
    assert session_one.stops == 1


def test_capture_interface_lock_refuses_second_owner(tmp_path):
    from dashboard.live_capture import InterfaceCaptureLock

    first = InterfaceCaptureLock("test-interface", str(tmp_path))
    second = InterfaceCaptureLock("test-interface", str(tmp_path))
    first.acquire()
    try:
        with pytest.raises(BlockingIOError):
            second.acquire()
    finally:
        first.release()

    second.acquire()
    second.release()
