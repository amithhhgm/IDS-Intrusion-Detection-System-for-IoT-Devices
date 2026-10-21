"""Process-wide ownership for the live packet capture and rule detector."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class _CaptureEntry:
    config_key: tuple[Any, ...]
    capture: Any
    sessions: set[str] = field(default_factory=set)


_lock = threading.RLock()
_captures: dict[str, _CaptureEntry] = {}


def acquire_shared_capture(
    interface: str,
    config_key: tuple[Any, ...],
    session_id: str,
    factory: Callable[[], Any],
) -> Any:
    """Return one running capture per interface, shared by all app sessions."""
    with _lock:
        entry = _captures.get(interface)
        if entry is not None and entry.config_key == config_key:
            entry.sessions.add(session_id)
            if not entry.capture.running and not entry.capture.error:
                entry.capture.start()
            return entry.capture

        if entry is not None:
            entry.capture.stop()
        capture = factory()
        capture.start()
        _captures[interface] = _CaptureEntry(
            config_key=config_key,
            capture=capture,
            sessions={session_id},
        )
        return capture


def release_shared_capture(interface: str, session_id: str) -> None:
    """Release one session's use; stop only after the final session leaves."""
    with _lock:
        entry = _captures.get(interface)
        if entry is None:
            return
        entry.sessions.discard(session_id)
        if not entry.sessions:
            entry.capture.stop()
            _captures.pop(interface, None)
