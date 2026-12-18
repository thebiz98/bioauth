import sys
import threading
import time

import pytest

from bioauth.core.types import AuthRequest, Outcome
from bioauth.fingerprint.fprintd import FprintdModality, map_verify_status


@pytest.mark.parametrize(
    "status,done,expected",
    [
        ("verify-match", True, Outcome.MATCH),
        ("verify-no-match", True, Outcome.NO_MATCH),
        ("verify-no-match", False, None),
        ("verify-retry-scan", False, None),
        ("verify-swipe-too-short", False, None),
        ("verify-finger-not-centered", False, None),
        ("verify-remove-and-retry", False, None),
        ("verify-disconnected", True, Outcome.UNAVAILABLE),
        ("verify-unknown-error", True, Outcome.ERROR),
        ("something-new", True, Outcome.ERROR),
        ("something-new", False, None),
    ],
)
def test_map_verify_status(status, done, expected):
    assert map_verify_status(status, done) is expected


def test_jeepney_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "jeepney", None)  # makes `import jeepney` raise ImportError
    m = FprintdModality()
    assert m.is_available() is False
    assert m.is_enrolled("u") is False
    req = AuthRequest("u", "sudo", time.monotonic() + 1)
    assert m.authenticate(req, threading.Event()).outcome is Outcome.UNAVAILABLE
