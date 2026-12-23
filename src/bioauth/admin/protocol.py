"""One JSON object per line between the window and the root helper (LLD 13). Input is hostile."""

from __future__ import annotations

import json
import math
import os
import select
import threading
import time
from typing import Any

from bioauth.core.errors import BioauthError

PROTOCOL = 1
MAX_REQUEST = 64 * 1024
MAX_ANSWER = 256 * 1024
MAX_ID = 2**53
WRITE_TIMEOUT = 10.0


class ProtocolError(BioauthError):
    """A request that ends the session: oversized or not a request at all."""


class EndOfInput(Exception):
    """The other side closed the stream."""


class LineReader:
    """Lines from a raw fd, never buffering more than `limit` + 1 bytes."""

    def __init__(self, fd: int, limit: int = MAX_REQUEST):
        self.fd = fd
        self.limit = limit
        self._buf = bytearray()
        self._poll = select.poll()
        self._poll.register(fd, select.POLLIN)

    def read_line(self, timeout: float) -> bytes | None:
        """The next line without its newline, or None if none completes within `timeout` seconds.

        Raises EndOfInput (a partial last line is dropped) or ProtocolError (line too long)."""
        end = time.monotonic() + timeout
        while True:
            i = self._buf.find(b"\n")
            if i >= 0:
                line = bytes(self._buf[:i])
                del self._buf[: i + 1]
                return line
            if len(self._buf) > self.limit:
                raise ProtocolError("request too long")
            wait = max(0.0, end - time.monotonic())
            events = self._poll.poll(math.ceil(wait * 1000))
            if not events:
                if time.monotonic() >= end:
                    return None
                continue
            if events[0][1] & select.POLLNVAL:
                raise EndOfInput
            try:
                chunk = os.read(self.fd, self.limit + 1 - len(self._buf))
            except BlockingIOError:
                continue
            except OSError as e:
                raise EndOfInput from e
            if not chunk:
                raise EndOfInput
            self._buf += chunk


def _no_constant(_: str) -> Any:
    raise ValueError("non-finite number")


def _finite(text: str) -> float:
    v = float(text)
    if not math.isfinite(v):
        raise ValueError("non-finite number")
    return v


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate key")
    return out


def parse_request(line: bytes) -> tuple[int, str, dict[str, Any]]:
    """(id, cmd, arguments) from `{"id": 1, "cmd": "x", <arguments>}`. Raises ProtocolError."""
    bad = ProtocolError("malformed request")
    try:
        obj = json.loads(
            line.decode("utf-8"),
            parse_constant=_no_constant,
            parse_float=_finite,
            object_pairs_hook=_unique,
        )
    except (ValueError, RecursionError):
        raise bad from None
    if not isinstance(obj, dict):
        raise bad
    rid, cmd = obj.pop("id", None), obj.pop("cmd", None)
    if type(rid) is not int or not 0 < rid <= MAX_ID or not isinstance(cmd, str):
        raise bad
    return rid, cmd, obj


class Writer:
    """Thread-safe JSON lines to a raw fd. Once the reader is gone or stuck, `broken` stays set."""

    def __init__(self, fd: int, limit: int = MAX_ANSWER, timeout: float = WRITE_TIMEOUT):
        self.fd = fd
        self.limit = limit
        self.timeout = timeout
        self.broken = False
        self._lock = threading.Lock()
        os.set_blocking(fd, False)

    def _ready(self, poller: select.poll, timeout: float) -> bool:
        return bool(poller.poll(math.ceil(timeout * 1000)))

    def send(self, obj: dict[str, Any], *, droppable: bool = False) -> bool:
        """Write one message; False if it was not sent. ValueError if it is too large or not JSON.

        A `droppable` message (a preview frame) is skipped when the pipe is full."""
        data = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        if len(data) > self.limit:
            raise ValueError("message too large")
        with self._lock:
            if self.broken:
                return False
            poller = select.poll()
            poller.register(self.fd, select.POLLOUT)
            if droppable and not self._ready(poller, 0):
                return False
            view = memoryview(data)
            end = time.monotonic() + self.timeout
            try:
                while view:
                    if not self._ready(poller, max(0.0, end - time.monotonic())):
                        break
                    try:
                        view = view[os.write(self.fd, view) :]
                    except BlockingIOError:
                        time.sleep(0.005)
                        if time.monotonic() >= end:
                            break
            except OSError:  # includes BrokenPipeError
                pass
            self.broken = bool(view)
            return not view
