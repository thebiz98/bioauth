"""Who has the camera, and the steps of enrolling, saving and testing (LLD 13).

The camera belongs to the window only while the window is in use and no test runs; the helper needs it for
a test, and the lock screen needs it whenever the user is elsewhere."""

from __future__ import annotations

import base64
import binascii
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QImage

from bioauth.core.config import Config, FaceCfg
from bioauth.face.samples import BATCH
from bioauth.gui.camera_view import BoxView, CameraView, ViewInfo
from bioauth.gui.enroll_panel import EnrollPanel, explain, sentence, summarise
from bioauth.gui.primitives import ConfirmDialog
from bioauth.gui.worker import TrialResult

AWAY_MS = 10_000  # an enrollment left longer than this is dropped
RELEASE_MS = 5_000  # how long the camera may take to be released for a test

CAMERA_OFF = "The camera is off while you are not using this window."
TEST_CAMERA = "Starting the test…"
_BUSY = ("enrolling", "checking", "saving", "removing", "test_auth", "test_release", "testing")
_GATE_HINTS = {
    "dark": "too dark",
    "noface": "I can't see your face",
    "multi": "one face only",
    "small": "move closer",
    "pose": "look straight at the camera",
}


class Flow(QObject):
    """States: idle, enrolling, checking, check_failed, ready, saving, save_failed, removing,
    test_auth, test_release, testing."""

    changed = Signal()  # state or enrollment

    def __init__(
        self,
        worker: Any,
        client: Any,
        view: CameraView,
        panel: EnrollPanel,
        log: Callable[[str, str], None],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.worker, self.client, self.view, self.panel, self.log = worker, client, view, panel, log
        self.state = "idle"
        self._test_live: float | None = None  # last liveness score of the running test
        self.status: dict | None = None  # the helper's last `status`, None until authorised
        self.cfg: Config | None = None
        self.usable = False
        self.camera_on = False
        self.camera_problem = ""
        self.vectors: list | None = None  # captured, not yet saved or discarded
        self.model_id = ""
        self.mode = "add"
        self._ticket = 0
        self._cancelled = False
        self._authorised = False  # the helper has answered for the pending test
        self.away_timer = QTimer(self)
        self.away_timer.setSingleShot(True)
        self.away_timer.setInterval(AWAY_MS)
        self.away_timer.timeout.connect(self._away_too_long)
        self.release_timer = QTimer(self)
        self.release_timer.setSingleShot(True)
        self.release_timer.setInterval(RELEASE_MS)
        self.release_timer.timeout.connect(self._release_timeout)

        worker.view.connect(self._on_view)
        worker.captured.connect(self._on_captured)
        worker.enroll_failed.connect(self._on_enroll_failed)
        worker.trial_done.connect(self._on_trial)
        worker.camera_error.connect(self._on_camera_error)
        worker.task_error.connect(self._on_task_error)
        worker.camera_released.connect(self._on_released)
        client.frame.connect(self._on_frame)
        panel.action.connect(self.action)
        view.retry_requested.connect(self.retry_camera)
        self._buttons()

    @property
    def busy(self) -> bool:
        return self.state in _BUSY

    @property
    def enrolled(self) -> bool | None:
        return None if self.status is None else bool(self.status.get("enrolled"))

    # ------------------------------------------------------------ camera

    def set_config(self, cfg: Config | None) -> None:
        if self.state in ("enrolling", "checking"):
            self._drop("The settings were reloaded, so enrollment was cancelled.")
        self.cfg = cfg
        self.camera_on, self.camera_problem = False, ""
        self.worker.set_config(cfg)
        self._sync()
        self._buttons()

    def set_usable(self, usable: bool) -> None:
        """Whether the window is active, visible and not minimised."""
        if usable == self.usable:
            return
        self.usable = usable
        if usable:
            self.away_timer.stop()
            self._sync()
            self._start_test()
            return
        if self.state in ("testing", "test_release"):
            self.cancel_test()
        elif self.state in ("enrolling", "test_auth"):
            self.away_timer.start()
        self._sync()

    def _sync(self) -> None:
        want = (
            self.usable
            and self.cfg is not None
            and not self.camera_problem
            and self.state not in ("test_release", "testing")
        )
        if want and not self.camera_on:
            self.camera_on = True
            self.view.show_message("Starting the camera…")
            self.worker.start_camera()
        elif not want and self.camera_on:
            self.camera_on = False
            self.worker.stop_camera()
        if not want:
            if self.cfg is None:
                self.view.show_message("The camera is off: there is no working config file.")
            elif self.camera_problem:
                self.view.show_message(self.camera_problem, retry=True)
            elif self.state in ("test_release", "testing"):
                if self.state == "test_release":
                    self.view.show_message(TEST_CAMERA)
            else:
                self.view.show_message(CAMERA_OFF)

    def retry_camera(self) -> None:
        self.camera_problem = ""
        self._sync()

    def _on_camera_error(self, message: str) -> None:
        if not self.camera_on:
            return
        self.camera_on = False
        self.camera_problem = message
        self.log("error", message)
        self._sync()

    def _on_view(self, image: QImage, boxes: list[BoxView], info: ViewInfo, update: Any) -> None:
        self.worker.view_done()
        if not self.camera_on:
            return
        self.view.set_view(image, boxes, info)
        if self.state == "enrolling" and update is not None:
            self.panel.set_progress(update.step, update.total)
            self.panel.set_step(sentence(update.title))
            kind = {"captured": "ok", "done": "ok", "multiple": "warn"}.get(update.state, "neutral")
            text = "Captured" if update.captured else sentence(update.hint) or "Hold still"
            self.panel.set_status(kind, text.rstrip("."))
        elif self.state == "checking":
            self.panel.set_status("neutral", sentence(info.hint).rstrip("."))

    # ------------------------------------------------------------ actions

    def action(self, name: str) -> None:
        if name == "cancel":
            self.cancel()
        elif name == "discard" and self.state in ("ready", "check_failed", "save_failed"):
            self._drop("The new samples were discarded.")
        elif name == "try_again" and self.state == "check_failed":
            self._check()
        elif name in ("save", "save_again") and self.state in ("ready", "save_failed"):
            self._save()
        elif self.state != "idle":
            return
        elif name in ("enroll", "add"):
            self._enroll("add")  # also right when nothing is enrolled, and never destroys samples
        elif name == "reenroll":
            self._confirm(
                "Replace your samples?",
                "All saved samples of your face are replaced by new ones once you save.",
                "Re-enroll",
                lambda: self._enroll("replace"),
            )
        elif name == "remove":
            self._confirm(
                "Remove your face?",
                "Your saved face samples are deleted. Face unlock stops working until you enroll again.",
                "Remove",
                self._remove,
                danger=True,
            )
        elif name == "test":
            self._test()
        elif name == "unlock":
            self.refresh_status()

    def _confirm(
        self, title: str, text: str, action: str, then: Callable[[], None], *, danger: bool = False
    ) -> None:
        dialog = ConfirmDialog(title, text, action, self.panel.window(), danger=danger)
        dialog.accepted.connect(lambda: then() if self.state == "idle" else None)
        dialog.finished.connect(dialog.deleteLater)
        dialog.open()

    def _set_state(self, state: str) -> None:
        self.state = state
        self._sync()
        self._buttons()

    def _buttons(self) -> None:
        state = self.state
        if self.cfg is None:
            self.panel.set_buttons(())
        elif state == "idle":
            shown = ("enroll", "add", "reenroll", "test", "remove")
            enabled: tuple[str, ...] = shown
            primary = "enroll"
            if self.enrolled is True:
                enabled, primary = ("add", "reenroll", "test", "remove"), ""
            elif self.enrolled is False:
                enabled = ("enroll",)
            self.panel.set_buttons(shown, enabled=enabled, primary=primary)
        elif state == "ready":
            self.panel.set_buttons(("save", "discard"), primary="save")
        elif state == "save_failed":
            self.panel.set_buttons(("save_again", "discard"), primary="save_again")
        elif state == "check_failed":
            self.panel.set_buttons(("try_again", "discard"), primary="try_again")
        elif state in ("saving", "removing"):
            self.panel.set_buttons(())
        else:
            self.panel.set_buttons(("cancel",))
        self.changed.emit()

    def cancel(self) -> None:
        if self.state in ("enrolling", "checking"):
            self._drop("Enrollment cancelled.")
        elif self.state.startswith("test"):
            self.cancel_test()

    def _drop(self, message: str) -> None:
        """Forget the running enrollment or the captured samples."""
        self.away_timer.stop()
        self.worker.cancel_task()
        self.vectors = None
        self.panel.set_progress(None)
        self.panel.set_status("", "")
        self.panel.set_step("")
        self.log("info", message)
        self._set_state("idle")

    def _away_too_long(self) -> None:
        if self.state == "enrolling":
            self._drop("Enrollment was cancelled because you left the window for more than 10 seconds.")
            self.panel.set_status("warn", "Enrollment cancelled")
        elif self.state == "test_auth":
            if self.client.busy():
                self.away_timer.start()  # the password prompt is still open
            else:
                self.cancel_test()

    # ------------------------------------------------------------ enrolling

    def _enroll(self, mode: str) -> None:
        self.mode = mode
        self.camera_problem = ""
        self.worker.enroll()
        self.panel.set_progress(0, BATCH)
        self.panel.set_step("Look straight at the camera.")
        self.panel.set_status("neutral", "Hold each pose for a moment")
        self._set_state("enrolling")
        if not self.usable:
            self.away_timer.start()

    def _on_enroll_failed(self, message: str) -> None:
        if self.state == "enrolling":
            self._drop(message)
            self.panel.set_status("error", "Enrollment stopped")
            self.panel.set_step("", message)

    def _on_task_error(self, message: str) -> None:
        if self.state == "enrolling":
            self._on_enroll_failed(message)
        elif self.state == "checking":
            self.log("error", message)
            self.panel.set_status("error", "Check failed")
            self.panel.set_step("The new samples could not be checked.", message)
            self._set_state("check_failed")

    def _on_captured(self, vectors: list, model_id: str) -> None:
        if self.state != "enrolling":
            return
        self.away_timer.stop()
        self.vectors, self.model_id = vectors, model_id
        self.panel.set_progress(len(vectors), len(vectors))
        self.log("ok", f"Recorded {len(vectors)} samples.")
        self._check()

    def _check(self) -> None:
        self.worker.trial(self.vectors, self.model_id)
        self.panel.set_step("Now a quick check: look straight at the camera.")
        self.panel.set_status("neutral", "Checking")
        self._set_state("checking")

    def _on_trial(self, result: TrialResult) -> None:
        if self.state != "checking":
            return
        score = "" if result.score is None else f" · score {result.score:.2f}"
        self.panel.set_progress(None)
        if not result.passed:
            self.panel.set_status("error", f"Check failed{score}")
            self.panel.set_step("These samples would not unlock, so they can't be saved.", result.reason)
            self.log("warn", result.reason)
            self._set_state("check_failed")
            return
        self.panel.set_status("warn" if result.warning else "ok", f"Check passed{score}")
        self.panel.set_step("Press Save to keep the samples. Saving asks for your password.", result.warning)
        if result.warning:
            self.log("warn", result.warning)
        self._set_state("ready")

    # ------------------------------------------------------------ helper actions

    def _save(self) -> None:
        self._set_state("saving")
        self.panel.set_step("Saving…")
        self.client.request(
            "save_samples",
            self._on_saved,
            model_id=self.model_id,
            vectors=[[float(x) for x in v] for v in self.vectors],
            mode=self.mode,
        )

    def _on_saved(self, data: dict | None, error: str) -> None:
        if data is None:
            self.log("error", f"Not saved: {error}")
            self.panel.set_status("error", "Not saved")
            self.panel.set_step("The samples are not saved yet.", sentence(error))
            self._set_state("save_failed")
            return
        self.vectors = None
        total = data.get("samples", 0)
        self.log("ok", f"Saved. You now have {total} samples.")
        self.panel.set_status("ok", f"Saved · {total} samples")
        self.panel.set_step("")
        self._set_state("idle")
        self.refresh_status()

    def _remove(self) -> None:
        self._set_state("removing")
        self.panel.set_step("Removing…")
        self.client.request("remove_samples", self._on_removed)

    def _on_removed(self, data: dict | None, error: str) -> None:
        self.panel.set_step("", "" if data is not None else sentence(error))
        if data is None:
            self.log("error", f"Not removed: {error}")
            self.panel.set_status("error", "Not removed")
        else:
            self.log("ok", "Your face samples were removed.")
            self.panel.set_status("ok", "Removed")
        self._set_state("idle")
        if data is not None:
            self.refresh_status()

    def refresh_status(self) -> None:
        self.client.request("status", self._on_status)

    def _on_status(self, data: dict | None, error: str) -> None:
        if data is None:
            self.log("error", error)
            return
        self.status = data
        if data.get("store_error"):
            text = "Your saved samples can't be read. Re-enroll to replace them."
            self.log("error", str(data["store_error"]))
        elif not data.get("enrolled"):
            text = "Not enrolled yet."
        else:
            batches = data.get("batches") or []
            parts = f" ({' + '.join(map(str, batches))})" if len(batches) > 1 else ""
            text = f"Enrolled · {data.get('samples', 0)} samples{parts}"
            if not data.get("model_ok"):
                text = "Enrolled with another face model: please re-enroll."
        self.panel.set_enrollment(text)
        self._buttons()

    # ------------------------------------------------------------ test unlock

    def _test(self) -> None:
        self._cancelled = self._authorised = False
        self.panel.set_progress(None)
        self.panel.set_status("neutral", "Starting")
        self.panel.set_step("Test unlock", "You may be asked for your password first.")
        self._set_state("test_auth")
        # Authorise first: the password prompt takes the focus, which would cancel a running test.
        self.client.request("status", self._on_authorised)

    def _on_authorised(self, data: dict | None, error: str) -> None:
        if data is not None:
            self._on_status(data, "")
        if self.state != "test_auth":
            return
        if data is None:
            self._end_test("error", "Test not run", sentence(error))
            return
        self._authorised = True
        self._start_test()

    def _start_test(self) -> None:
        """Once authorised and in front again: free the camera for the helper."""
        if self.state != "test_auth" or not (self._authorised and self.usable):
            return
        self.away_timer.stop()
        self.panel.set_step("Look at the camera as you would to unlock.")
        self.panel.set_status("neutral", "Testing")
        self.state = "test_release"
        self.camera_on = False
        self.view.show_message(TEST_CAMERA)
        self._ticket = self.worker.stop_camera()
        self.release_timer.start()
        self._buttons()

    def _on_released(self, ticket: int) -> None:
        if self.state != "test_release" or ticket != self._ticket:
            return
        self.release_timer.stop()
        self.state = "testing"
        self._test_live = None
        self.client.request("test_unlock", self._on_test_result)

    def _release_timeout(self) -> None:
        if self.state == "test_release":
            self._end_test("error", "Test not run", "The camera did not respond.")

    def cancel_test(self) -> None:
        if self.state == "testing":
            if not self._cancelled:
                self._cancelled = True
                self.panel.set_status("neutral", "Stopping")
                self.client.request("cancel")
            return  # the camera stays with the helper until it has answered
        if self.state in ("test_auth", "test_release"):
            self.release_timer.stop()
            self._end_test("neutral", "Test cancelled", "")

    def _on_frame(self, data: dict) -> None:
        if self.state != "testing" or not self.usable:
            return
        try:
            image = QImage.fromData(base64.b64decode(data["jpeg"], validate=True), "JPG")
            boxes = [BoxView(*(float(v) for v in box)) for box in data["boxes"][:8]]
        except (KeyError, TypeError, ValueError, binascii.Error):
            return
        if image.isNull():
            return
        face = self.cfg.face if self.cfg is not None else FaceCfg()
        match, live = (
            v if isinstance(v, int | float) else None for v in (data.get("score"), data.get("liveness"))
        )
        if live is not None:
            self._test_live = live  # scored once per round, so it stays up until the next one
        info = ViewInfo(
            _GATE_HINTS.get(data.get("gate"), ""),
            state="multiple" if len(boxes) > 1 else "waiting",
            liveness=self._test_live,
            needs=face.liveness.threshold,
            match=match,
            match_needs=face.match_threshold,
        )
        self.view.set_view(image, boxes, info)

    def _on_test_result(self, data: dict | None, error: str) -> None:
        if self.state != "testing":
            return
        if data is None:
            self._end_test("error", "Test not run", sentence(error))
            return
        outcome, score = str(data.get("outcome")), data.get("score")
        face, detail = (self.cfg.face if self.cfg is not None else FaceCfg()), str(data.get("detail", ""))
        reason = explain(outcome, detail, face.match_threshold, face.liveness.threshold)
        if isinstance(score, int | float):
            reason = f"{summarise(outcome, score, detail, face)}. {reason}"
        if outcome == "cancelled":
            self._end_test("neutral", "Test cancelled", "")
        elif data.get("matched") is True:
            self._end_test("ok", "Would unlock", reason)
        else:
            self._end_test("error", "Would not unlock", reason)

    def _end_test(self, kind: str, title: str, reason: str) -> None:
        self.away_timer.stop()
        self.panel.set_status(kind, title)
        self.panel.set_step("", reason)
        self.log({"ok": "ok", "error": "warn"}.get(kind, "info"), f"Test unlock: {title}. {reason}".strip())
        self._set_state("idle")

    def shutdown(self) -> None:
        self.away_timer.stop()
        self.release_timer.stop()
        self.vectors = None
