"""Stand-ins for the camera worker and the helper client, and a fake system for the window."""

from __future__ import annotations

from types import SimpleNamespace

from PySide6.QtCore import QObject, Signal

PAM = "auth requisite pam_nologin.so\n@include common-auth\n"
CONFIG = """\
[general]
timeout_seconds = 4.0
no_face_abort_seconds = 2.0

[policy.services]
gdm-password = "lockscreen_only"

[face]
match_threshold = 0.50

[face.camera]
type = "opencv"
devices = ["{first}", "{second}"]
"""


class FakeWorker(QObject):
    view = Signal(object, object, object, object)
    captured = Signal(object, str)
    enroll_failed = Signal(str)
    trial_done = Signal(object)
    camera_error = Signal(str)
    task_error = Signal(str)
    camera_released = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []
        self.ticket = 0
        self.camera_on = False
        self.trials: list[list] = []

    def set_config(self, cfg) -> None:  # noqa: ANN001
        self.calls.append("config")
        self.camera_on = False

    def start_camera(self) -> None:
        self.calls.append("start")
        self.camera_on = True

    def stop_camera(self) -> int:
        self.calls.append("stop")
        self.camera_on = False
        self.ticket += 1
        return self.ticket

    def enroll(self) -> None:
        self.calls.append("enroll")

    def trial(self, vectors: list, model_id: str) -> None:
        self.calls.append("trial")
        self.trials.append(vectors)

    def cancel_task(self) -> None:
        self.calls.append("cancel")

    def view_done(self) -> None:
        pass

    def stop(self) -> bool:
        self.calls.append("quit")
        self.camera_on = False
        return True

    def release(self) -> None:
        """Acknowledge the last `stop_camera`."""
        self.camera_released.emit(self.ticket)


class FakeClient(QObject):
    frame = Signal(dict)

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[SimpleNamespace] = []
        self.ready = False
        self.closed = False

    def request(self, cmd, on_done=None, **args) -> int:  # noqa: ANN001
        self.sent.append(SimpleNamespace(cmd=cmd, args=args, on_done=on_done, answered=False))
        return len(self.sent)

    def busy(self) -> bool:
        return any(not r.answered for r in self.sent)

    def commands(self) -> list[str]:
        return [r.cmd for r in self.sent]

    def answer(self, cmd: str, data: dict | None = None, error: str = "") -> None:
        """Answer the oldest waiting `cmd`; with an `error` there is no data."""
        req = next(r for r in self.sent if r.cmd == cmd and not r.answered)
        req.answered = True
        if req.on_done is not None:
            req.on_done(None if error else (data or {}), error)

    def shutdown(self) -> None:
        self.closed = True


def status(enrolled: bool = True, **extra) -> dict:  # noqa: ANN003
    data = {
        "enrolled": enrolled,
        "samples": 16 if enrolled else 0,
        "batches": [8, 8] if enrolled else [],
        "model_ok": enrolled,
        "store_error": "",
        "config_error": "",
    }
    return {**data, **extra}


class System:
    """A config file, camera directory and PAM directory under `root`."""

    def __init__(self, root) -> None:  # noqa: ANN001
        etc = root / "etc"
        etc.mkdir(mode=0o755)
        self.by_id = root / "by-id"
        self.by_id.mkdir()
        names = ("usb-Example_Webcam", "usb-Other_Cam", "usb-Third_Infrared_Camera")
        self.cameras = [str(self.by_id / f"{n}-video-index0") for n in names]
        for path in self.cameras:
            open(path, "w").close()
        self.config = etc / "config.toml"
        self.write(CONFIG.format(first=self.cameras[0], second=self.cameras[1]))
        self.pam = root / "pam.d"
        self.pam.mkdir()
        (self.pam / "gdm-password").write_text(PAM)

    def write(self, text: str) -> None:
        self.config.write_text(text)
        self.config.chmod(0o644)

    def kwargs(self) -> dict:
        import os

        return {
            "config_path": str(self.config),
            "config_uid": os.getuid(),
            "by_id_dir": str(self.by_id),
            "pam_dir": str(self.pam),
            "run_doctor": lambda out: out("cameras: 2\nmodels: checksum OK") or 0,
        }
