"""The window's side of the helper pipe: `pkexec bioauth gui-helper` in a QProcess (LLD 13)."""

from __future__ import annotations

import json
import os
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, QProcess, Signal

from bioauth.admin import protocol
from bioauth.cli import pam_config

PKEXEC = "/usr/bin/pkexec"
# The installed venv script, next to the PAM entry. Never looked up through PATH or the working directory.
HELPER_PATH = os.path.join(os.path.dirname(pam_config.DEFAULT_ENTRY), "bioauth")
CLOSE_WAIT_MS = 1000  # how long shutdown may block the UI
DRAIN_WAIT_MS = 5000  # how long to wait for a slow helper once the window is gone
STDERR_LINES = 20
STDERR_WIDTH = 300

DISMISSED = "The password prompt was closed, so nothing was changed."
DENIED = "Not authorised: the password was not accepted or could not be asked for. Nothing was changed."

Callback = Callable[["dict[str, Any] | None", str], None]  # (data, "") or (None, message for the user)


@dataclass
class _Request:
    rid: int
    line: bytes
    on_done: Callback | None


class HelperClient(QObject):
    """Starts the helper on the first request, queues until it is ready and matches answers by id.

    `command` replaces pkexec and the helper in tests."""

    frame = Signal(dict)  # data of a `frame` event

    def __init__(self, command: list[str] | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._command = command
        self._proc: QProcess | None = None  # the running helper
        self._spare: QProcess | None = None  # the process object, reused
        self._run = 0  # which process object the signals belong to
        self._orphans: list[QProcess] = []
        self._pending: dict[int, _Request] = {}
        self._next_id = 0
        self._ready = False
        self._failure = ""  # the helper's own reason, if it gave one before ending
        self._buf = bytearray()
        self._err = bytearray()
        self.stderr_lines: deque[str] = deque(maxlen=STDERR_LINES)

    @property
    def ready(self) -> bool:
        """True while an authorised helper is running, so a request asks for no password."""
        return self._ready

    def busy(self) -> bool:
        return bool(self._pending)

    def request(self, cmd: str, on_done: Callback | None = None, **args: Any) -> int:
        self._next_id += 1
        rid = self._next_id
        line = json.dumps({"id": rid, "cmd": cmd, **args}, separators=(",", ":"), allow_nan=False)
        data = line.encode() + b"\n"
        if len(data) > protocol.MAX_REQUEST:
            if on_done is not None:
                on_done(None, "This request is too large to send.")
            return rid
        self._pending[rid] = _Request(rid, data, on_done)
        if self._proc is None:
            self._start()
        elif self._ready:
            self._proc.write(data)
        return rid

    def _resolve(self) -> tuple[list[str], str]:
        if self._command is not None:
            return self._command, ""
        if not os.path.isfile(PKEXEC):
            return [], f"{PKEXEC} is not installed, so protected actions are not possible."
        if not os.path.isfile(HELPER_PATH):
            return [], f"bioauth is not installed: {HELPER_PATH} is missing. Run the installer."
        return [PKEXEC, HELPER_PATH, "gui-helper"], ""

    def _start(self) -> None:
        command, problem = self._resolve()
        if problem:
            self._fail_all(problem)
            return
        proc = self._spare
        if proc is None or proc.state() != QProcess.ProcessState.NotRunning:
            proc = self._new_process()
        proc.setProgram(command[0])
        proc.setArguments(command[1:])
        self._spare = self._proc = proc
        self._ready, self._failure = False, ""
        self._buf.clear()
        self._err.clear()
        self.stderr_lines.clear()
        proc.start()

    def _new_process(self) -> QProcess:
        """One process object is restarted for each helper: deleting a QProcess with Python slots from
        its own signals crashes PySide. A replaced one (still stopping) stays until the client goes."""
        proc = QProcess(self)
        proc.setWorkingDirectory("/")
        # The slots get a number, not the process: a slot must not hold the object it is connected to.
        self._run += 1
        run = self._run
        proc.readyReadStandardOutput.connect(lambda: self._on_stdout(run))
        proc.readyReadStandardError.connect(lambda: self._on_stderr(run))
        proc.finished.connect(lambda code, status: self._on_finished(run, code, status))
        proc.errorOccurred.connect(lambda error: self._on_error(run, error))
        return proc

    # ------------------------------------------------------------ reading

    def _current(self, run: int) -> QProcess | None:
        return self._proc if run == self._run else None

    def _on_stderr(self, run: int) -> None:
        proc = self._current(run)
        if proc is None:
            return
        self._err += bytes(proc.readAllStandardError())
        *lines, rest = self._err.split(b"\n")
        self._err = bytearray(rest[-STDERR_WIDTH:])
        for line in lines[-STDERR_LINES:]:
            self.stderr_lines.append(line[:STDERR_WIDTH].decode("utf-8", "replace"))

    def _on_stdout(self, run: int) -> None:
        proc = self._current(run)
        if proc is None:
            return
        self._buf += bytes(proc.readAllStandardOutput())
        while self._current(run) is not None:
            i = self._buf.find(b"\n")
            if i > protocol.MAX_ANSWER or (i < 0 and len(self._buf) > protocol.MAX_ANSWER):
                self._abort("The helper sent too much data.")
                return
            if i < 0:
                return
            line = bytes(self._buf[:i])
            del self._buf[: i + 1]
            self._on_line(line)

    def _on_line(self, line: bytes) -> None:
        try:
            msg = json.loads(line)
            rid = msg["id"]
            event = msg.get("event")
            data = msg.get("data")
            if data is not None and not isinstance(data, dict):
                raise ValueError("data")
            ok = None if event else msg["ok"] is True
            error = "" if ok is not False else str(msg["error"])
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            self._abort("The helper sent an answer the window does not understand.")
            return
        if event == "ready":
            self._ready = True
            for req in list(self._pending.values()):
                self._proc.write(req.line)
        elif event == "frame":
            if rid in self._pending and data is not None:
                self.frame.emit(data)
        elif rid in (0, None) and ok is False:
            self._failure = error  # a refusal, or a request it could not read; it exits next
        elif type(rid) is int and rid in self._pending:
            req = self._pending.pop(rid)
            if req.on_done is not None:
                req.on_done((data or {}) if ok else None, error)

    # ------------------------------------------------------------ ending

    def _abort(self, message: str) -> None:
        proc = self._detach()
        if proc is not None:
            self._close(proc, 200)
        self._fail_all(message)

    def _detach(self) -> QProcess | None:
        proc, self._proc, self._ready = self._proc, None, False
        self._buf.clear()
        return proc

    def _on_error(self, run: int, error: QProcess.ProcessError) -> None:
        proc = self._current(run)
        if proc is not None and error == QProcess.ProcessError.FailedToStart:
            self._detach()
            self._fail_all("The helper could not be started.")

    def _on_finished(self, run: int, code: int, status: QProcess.ExitStatus) -> None:
        self._on_stdout(run)  # a refusal may still be in the pipe
        self._on_stderr(run)
        proc = self._current(run)
        if proc is None:
            return
        was_ready = self._ready
        self._detach()
        normal = status == QProcess.ExitStatus.NormalExit
        if self._failure:
            message = self._failure
        elif not was_ready and normal and code == 126:
            message = DISMISSED
        elif not was_ready and normal and code == 127:
            message = DENIED
        else:
            message = "The helper stopped unexpectedly. Try again."
            if self.stderr_lines:
                message += f" ({self.stderr_lines[-1]})"
        self._fail_all(message)

    def _fail_all(self, message: str) -> None:
        """Every waiting request fails once. A callback may already send a new one."""
        pending, self._pending = self._pending, {}
        for req in pending.values():
            if req.on_done is not None:
                req.on_done(None, message)

    def _close(self, proc: QProcess, wait_ms: int) -> None:
        """End of input makes the helper exit. A root process can't be killed from here, so a slow one is
        kept and reaped later instead of blocking."""
        proc.closeWriteChannel()
        if proc.state() != QProcess.ProcessState.NotRunning and not proc.waitForFinished(wait_ms):
            self._orphans.append(proc)

    def shutdown(self) -> None:
        """Stop the helper. Waiting requests are dropped without their callbacks."""
        self._pending.clear()
        proc = self._detach()
        if proc is not None:
            self._close(proc, CLOSE_WAIT_MS)

    def drain(self, wait_ms: int = DRAIN_WAIT_MS) -> None:
        """Called once the window is gone: reap helpers that were slow to stop."""
        for proc in self._orphans:
            if proc.state() != QProcess.ProcessState.NotRunning and not proc.waitForFinished(wait_ms):
                proc.kill()
                proc.waitForFinished(200)
        self._orphans.clear()
