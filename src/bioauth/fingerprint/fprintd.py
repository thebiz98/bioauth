"""Fingerprint modality backed by fprintd over the system D-Bus (jeepney, imported lazily)."""

from __future__ import annotations

import contextlib
import threading
import time
from typing import Any

from bioauth.core.types import AuthRequest, AuthResult, Outcome

_BUS = "net.reactivated.Fprint"
_MANAGER = ("/net/reactivated/Fprint/Manager", "net.reactivated.Fprint.Manager")
_DEV_IFACE = "net.reactivated.Fprint.Device"

_RETRY_PREFIXES = ("verify-retry-scan", "verify-swipe-too-short", "verify-finger-not-centered")
_RETRY_EXACT = {"verify-remove-and-retry"}


def map_verify_status(status: str, done: bool) -> Outcome | None:
    """Map an fprintd VerifyStatus signal to an Outcome; None means keep waiting."""
    if status == "verify-match":
        return Outcome.MATCH
    if status == "verify-no-match":
        return Outcome.NO_MATCH if done else None
    if status in _RETRY_EXACT or status.startswith(_RETRY_PREFIXES):
        return None
    if status == "verify-disconnected":
        return Outcome.UNAVAILABLE
    if status == "verify-unknown-error":
        return Outcome.ERROR
    return Outcome.ERROR if done else None


def _has_jeepney() -> bool:
    try:
        import jeepney  # noqa: F401
    except ImportError:
        return False
    return True


class FprintdModality:
    name = "fingerprint"

    def __init__(self, **options: Any):
        self.options = options

    # --- D-Bus helpers (jeepney imported lazily) ---
    def _call(self, conn: Any, path: str, iface: str, member: str, sig: str = "", body: tuple = ()):
        from jeepney import DBusAddress, new_method_call

        msg = new_method_call(DBusAddress(path, _BUS, iface), member, sig, body)
        return conn.send_and_get_reply(msg, timeout=3).body

    def _default_device(self, conn: Any) -> str:
        return self._call(conn, _MANAGER[0], _MANAGER[1], "GetDefaultDevice")[0]

    def is_available(self) -> bool:
        if not _has_jeepney():
            return False
        try:
            from jeepney.io.blocking import open_dbus_connection

            with contextlib.closing(open_dbus_connection(bus="SYSTEM")) as conn:
                self._default_device(conn)
            return True
        except Exception:
            return False

    def is_enrolled(self, user: str) -> bool:
        if not _has_jeepney():
            return False
        try:
            from jeepney.io.blocking import open_dbus_connection

            with contextlib.closing(open_dbus_connection(bus="SYSTEM")) as conn:
                dev = self._default_device(conn)
                body = self._call(conn, dev, _DEV_IFACE, "ListEnrolledFingers", "s", (user,))
                return len(body[0]) > 0
        except Exception:
            return False

    def authenticate(self, req: AuthRequest, cancel: threading.Event) -> AuthResult:
        def r(o: Outcome, detail: str = "") -> AuthResult:
            return AuthResult(self.name, o, None, detail)

        if not _has_jeepney():
            return r(Outcome.UNAVAILABLE, "jeepney missing")
        try:
            return self._verify(req, cancel, r)
        except Exception as e:
            return r(Outcome.ERROR, type(e).__name__)

    def _verify(self, req: AuthRequest, cancel: threading.Event, r: Any) -> AuthResult:
        from jeepney import DBusAddress, MatchRule, message_bus, new_method_call
        from jeepney.io.blocking import Proxy, open_dbus_connection

        with contextlib.closing(open_dbus_connection(bus="SYSTEM")) as conn:
            try:
                dev = self._default_device(conn)
            except Exception:
                return r(Outcome.UNAVAILABLE, "no device")
            addr = DBusAddress(dev, _BUS, _DEV_IFACE)
            try:
                self._call(conn, dev, _DEV_IFACE, "Claim", "s", (req.user,))
            except Exception:
                return r(Outcome.UNAVAILABLE, "device busy")
            rule = MatchRule(type="signal", interface=_DEV_IFACE, member="VerifyStatus", path=dev)
            try:
                Proxy(message_bus, conn).AddMatch(rule)
                with conn.filter(rule) as queue:
                    conn.send_and_get_reply(new_method_call(addr, "VerifyStart", "s", ("any",)))
                    try:
                        while True:
                            if cancel.is_set():
                                return r(Outcome.CANCELLED)
                            left = req.deadline - time.monotonic()
                            if left <= 0:
                                return r(Outcome.TIMEOUT)
                            try:
                                msg = conn.recv_until_filtered(queue, timeout=min(left, 0.25))
                            except TimeoutError:
                                continue
                            status, done = msg.body
                            outcome = map_verify_status(status, bool(done))
                            if outcome is not None:
                                return r(outcome, status)
                    finally:
                        with contextlib.suppress(Exception):
                            conn.send_and_get_reply(new_method_call(addr, "VerifyStop"), timeout=2)
            finally:
                with contextlib.suppress(Exception):
                    self._call(conn, dev, _DEV_IFACE, "Release")
