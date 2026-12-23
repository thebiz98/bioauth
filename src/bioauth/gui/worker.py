"""The camera thread: preview, enrollment and the check of new samples (LLD 13).

One thread owns the camera and the models. Commands may be called from any thread; results are signals.
Frames are only turned into pictures for the window: nothing is written or logged."""

from __future__ import annotations

import math
import os
import queue
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtGui import QImage

from bioauth.core import registry
from bioauth.core.config import ComponentCfg, Config, FaceCfg
from bioauth.core.errors import BioauthError, DeviceUnavailable
from bioauth.core.types import FaceBox, FaceTemplateSet, Frame
from bioauth.face.enroll import EnrollLimits, EnrollSession
from bioauth.face.matcher import best_score
from bioauth.face.pose import estimate_pose, face_ratio, is_frontal
from bioauth.face.quality import too_dark
from bioauth.gui.camera_view import BoxView, ViewInfo

ENROLL_TIMEOUT = 120.0  # seconds with the camera on
TRIAL_TIMEOUT = 8.0
NO_FRAME_TIMEOUT = 3.0
FRAME_INTERVAL = 1 / 30
LIVENESS_INTERVAL = 0.5  # seconds between liveness readings in the preview
_MODEL_KEYS = {"yunet": ("model",), "sface": ("model",), "minifasnet": ("model_v1se", "model_v2")}
CAMERA_BUSY = "The camera is busy or missing. Close other apps that use it, then press Retry."


@dataclass(frozen=True)
class TrialResult:
    """Did the new samples unlock? A `warning` does not stop them being saved; a failure does."""

    passed: bool
    score: float | None = None
    warning: str = ""
    reason: str = ""


def gate_hint(frame: Frame, faces: list[FaceBox], cfg: FaceCfg) -> str:
    """Why `FaceModality` would skip this frame, or "" if it is usable."""
    if too_dark(frame, cfg.min_brightness):
        return "too dark"
    if not faces:
        return "I can't see your face"
    if len(faces) > 1:
        return "one face only"
    if face_ratio(faces[0], frame) < cfg.min_face_ratio:
        return "move closer"
    pose = estimate_pose(faces[0].landmarks)
    if not is_frontal(pose, cfg.max_yaw, cfg.pitch_min, cfg.pitch_max):
        return "look straight at the camera"
    return ""


class Trial:
    """The unlock decision of `FaceModality`, one frame at a time, against samples not yet saved."""

    def __init__(self, vectors: list, model_id: str, cfg: Config, embedder: Any, liveness: Any):
        self.cfg = cfg.face
        self.embedder = embedder
        self.liveness = liveness
        self.template = FaceTemplateSet("", model_id, list(vectors), datetime.now(UTC))
        lv = self.cfg.liveness
        self.need = (
            max(self.cfg.consecutive_matches, lv.frames) if lv.enabled else self.cfg.consecutive_matches
        )
        self.samples: list[tuple[Frame, FaceBox]] = []
        self.streak = 0
        self.failures = 0
        self.best: float | None = None
        self.matched: float | None = None  # score of a full run of matches
        self.warning = ""
        self.hint = "look straight at the camera"

    def process(self, frame: Frame, faces: list[FaceBox]) -> TrialResult | None:
        """The result once decided, else None."""
        cfg = self.cfg
        self.hint = gate_hint(frame, faces, cfg)
        if self.hint:
            return self._reset()
        score = best_score(self.embedder.embed(frame, faces[0]), self.template)
        self.best = score if self.best is None else max(self.best, score)
        if not score >= cfg.match_threshold:
            self.hint = "hold still"
            return self._reset()
        self.hint = "hold still"
        self.streak += 1
        if not cfg.liveness.enabled:
            return TrialResult(True, score) if self.streak >= self.need else None
        self.samples.append((frame.copy(), faces[0]))
        del self.samples[: -cfg.liveness.frames]
        if self.streak < self.need:
            return None
        self.matched = score
        try:
            live = float(self.liveness.score(list(self.samples)))
        except Exception:
            live = math.nan
        if not (math.isfinite(live) and 0.0 <= live <= 1.0):
            return TrialResult(True, score, "The photo check could not run, so unlocking would fail.")
        if live >= cfg.liveness.threshold:
            return TrialResult(True, score)
        self.failures += 1
        self.warning = (
            f"Your face matched, but the photo check scored {live:.2f} (needs {cfg.liveness.threshold:.2f}). "
            "Unlocking may fail; try more light on your face."
        )
        self._reset()
        return TrialResult(True, score, self.warning) if self.failures >= cfg.liveness.max_failures else None

    def _reset(self) -> None:
        self.streak = 0
        self.samples.clear()

    def expired(self) -> TrialResult:
        if self.matched is not None:
            return TrialResult(True, self.matched, self.warning)
        if self.best is None:
            reason = "Your face was not seen well enough. Face the camera in good light."
        else:
            reason = "Your face did not match the new samples well enough."
        return TrialResult(False, self.best, reason=reason)


def to_image(frame: Frame) -> QImage:
    """A BGR frame as a QImage that owns its pixels."""
    h, w = frame.shape[:2]
    return QImage(frame.tobytes(), w, h, 3 * w, QImage.Format.Format_BGR888).copy()


def box_views(faces: list[FaceBox]) -> list[BoxView]:
    return [BoxView(f.x, f.y, f.w, f.h, f.score) for f in faces]


def _build(kind: str, component: ComponentCfg) -> Any:
    for key in _MODEL_KEYS.get(component.type, ()):
        path = component.options.get(key)
        if isinstance(path, str) and not os.path.isfile(path):
            raise BioauthError(f"Model file missing: {path}. Run the installer again.")
    return registry.build(kind, component)


class CameraWorker(QThread):
    """Idle until `start_camera`; then previews, or runs the enrollment or trial it was given."""

    view = Signal(object, object, object, object)  # QImage, [BoxView], ViewInfo, EnrollUpdate | None
    captured = Signal(object, str)  # vectors, model id
    enroll_failed = Signal(str)
    trial_done = Signal(object)  # TrialResult
    camera_error = Signal(str)  # the camera has been released
    task_error = Signal(str)  # the enrollment or trial could not run
    camera_released = Signal(int)  # the ticket of the `stop_camera` call

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        build: Callable[[str, ComponentCfg], Any] = _build,
        clock: Callable[[], float] = time.monotonic,
        interval: float = FRAME_INTERVAL,
    ) -> None:
        super().__init__(parent)
        self._build = build
        self._clock = clock
        self._interval = interval
        self._commands: queue.Queue[Callable[[], None]] = queue.Queue()
        self._quit = False
        self._ticket = 0
        self._view_pending = False
        # Everything below belongs to the worker thread.
        self._cfg: Config | None = None
        self._parts: dict[str, Any] = {}
        self._camera: Any = None  # open camera
        self._session: EnrollSession | None = None
        self._trial: Trial | None = None
        self._active = 0.0  # seconds the current task has had the camera
        self._last: float | None = None
        self._last_frame = 0.0
        self._reset_reading()

    # ------------------------------------------------------------ commands (any thread)

    def _post(self, command: Callable[[], None]) -> None:
        self._commands.put(command)
        if not self.isRunning() and not self._quit:
            self.start()

    def set_config(self, cfg: Config | None) -> None:
        """Release the camera, drop any task and use `cfg` from now on."""
        self._post(lambda: self._do_config(cfg))

    def start_camera(self) -> None:
        self._post(self._do_open)

    def stop_camera(self) -> int:
        """Release the camera, keeping the task. `camera_released(ticket)` follows once it is free."""
        self._ticket += 1
        ticket = self._ticket
        self._post(lambda: self._do_release(ticket))
        return ticket

    def enroll(self) -> None:
        self._post(self._do_enroll)

    def trial(self, vectors: list, model_id: str) -> None:
        self._post(lambda: self._do_trial(list(vectors), model_id))

    def cancel_task(self) -> None:
        self._post(self._drop_task)

    def view_done(self) -> None:
        """The window has shown a view; until then newer frames are dropped."""
        self._view_pending = False

    def stop(self, wait_ms: int = 3000) -> bool:
        """End the thread, releasing the camera. False if a hung camera kept it running."""
        self._quit = True
        self._commands.put(lambda: None)
        return self.wait(wait_ms)

    # ------------------------------------------------------------ thread

    def run(self) -> None:
        while not self._quit:
            try:
                command = self._commands.get(block=self._camera is None)
                command()
                continue
            except queue.Empty:
                pass
            start = time.monotonic()
            try:
                self._tick()
            except Exception as e:
                self._fail_task(e)
            time.sleep(max(0.0, self._interval - (time.monotonic() - start)))
        self._close_camera()

    def _do_config(self, cfg: Config | None) -> None:
        self._close_camera()
        self._drop_task()
        self._parts.clear()
        self._cfg = cfg

    def _part(self, name: str) -> Any:
        if name not in self._parts:
            face = self._cfg.face
            component = face.liveness.component if name == "liveness" else getattr(face, name)
            self._parts[name] = self._build(name, component)
        return self._parts[name]

    def _do_open(self) -> None:
        if self._camera is not None or self._cfg is None:
            return
        try:
            self._part("detector")
            camera = self._part("camera")
            camera.open()
        except DeviceUnavailable:
            self.camera_error.emit(CAMERA_BUSY)
            return
        except Exception as e:
            self.camera_error.emit(self._message(e))
            return
        self._camera = camera
        self._view_pending = False
        self._last_frame = self._clock()
        self._last = None
        self._reset_reading()

    def _close_camera(self) -> None:
        camera, self._camera = self._camera, None
        if camera is not None:
            try:
                camera.close()
            except Exception:  # noqa: S110 - nothing else can free it
                pass

    def _do_release(self, ticket: int) -> None:
        self._close_camera()
        self.camera_released.emit(ticket)

    def _do_enroll(self) -> None:
        self._drop_task()
        if self._cfg is None:
            return
        try:
            self._session = EnrollSession(
                self._part("detector"),
                self._part("embedder"),
                limits=EnrollLimits.from_face_cfg(self._cfg.face),
            )
        except Exception as e:
            self.task_error.emit(self._message(e))

    def _do_trial(self, vectors: list, model_id: str) -> None:
        self._drop_task()
        if self._cfg is None:
            return
        try:
            liveness = self._part("liveness") if self._cfg.face.liveness.enabled else None
            self._trial = Trial(vectors, model_id, self._cfg, self._part("embedder"), liveness)
        except Exception as e:
            self.task_error.emit(self._message(e))

    def _drop_task(self) -> None:
        self._session = self._trial = None
        self._active, self._last = 0.0, None
        self._reset_reading()

    @staticmethod
    def _message(e: BaseException) -> str:
        return str(e) if isinstance(e, BioauthError) else f"Something went wrong ({type(e).__name__})."

    def _fail_task(self, e: BaseException) -> None:
        had_task = self._session is not None or self._trial is not None
        self._drop_task()
        if had_task:
            self.task_error.emit(self._message(e))
        else:
            self._close_camera()
            self.camera_error.emit(self._message(e))

    def _advance(self) -> None:
        """Task time only runs with the camera on; a pause counts as one second, which ends any hold."""
        now = self._clock()
        self._active += 1.0 if self._last is None else max(0.0, now - self._last)
        self._last = now

    def _tick(self) -> None:
        frame = self._camera.read()
        now = self._clock()
        if frame is None:
            if now - self._last_frame > NO_FRAME_TIMEOUT:
                self._close_camera()
                self.camera_error.emit(CAMERA_BUSY)
            return
        self._last_frame = now
        if self._session is not None:
            self._tick_enroll(frame)
        elif self._trial is not None:
            self._tick_trial(frame)
        else:
            self._tick_preview(frame)

    def _send(
        self, frame: Frame, faces: list, info: ViewInfo, update: Any = None, must: bool = False
    ) -> None:
        if must or not self._view_pending:
            self._view_pending = True
            self.view.emit(to_image(frame), box_views(faces), info, update)

    def _tick_preview(self, frame: Frame) -> None:
        if self._view_pending:
            return
        cfg = self._cfg.face
        faces = [] if too_dark(frame, cfg.min_brightness) else self._part("detector").detect(frame)
        hint = gate_hint(frame, faces, cfg)
        if hint:
            self._live_samples.clear()
            self._reading = None
        elif cfg.liveness.enabled:
            hint = self._read_liveness(frame, faces[0])
        self._send(frame, faces, ViewInfo(hint, liveness=self._reading, needs=cfg.liveness.threshold))

    def _reset_reading(self) -> None:
        self._live_samples: list[tuple[Frame, FaceBox]] = []  # usable frames in a row, newest last
        self._reading: float | None = None
        self._next_reading = 0.0
        self._live_broken = False

    def _read_liveness(self, frame: Frame, face: FaceBox) -> str:
        """Update the reading now and then, over as many frames as an unlock uses. A hint if it can't run."""
        frames = self._cfg.face.liveness.frames
        if not self._live_broken:
            self._live_samples.append((frame.copy(), face))
            del self._live_samples[:-frames]
            now = self._clock()
            if len(self._live_samples) == frames and now >= self._next_reading:
                self._next_reading = now + LIVENESS_INTERVAL
                try:
                    live = float(self._part("liveness").score(list(self._live_samples)))
                except Exception:  # only a display: the preview goes on without it
                    live = math.nan
                self._live_broken = not 0.0 <= live <= 1.0  # also true for NaN
                self._reading = None if self._live_broken else live
        return "the liveness check could not run" if self._live_broken else ""

    def _tick_enroll(self, frame: Frame) -> None:
        self._advance()
        session = self._session
        if self._active > ENROLL_TIMEOUT:
            count = len(session.vectors)
            self._drop_task()
            self.enroll_failed.emit(f"Enrollment took too long ({count} samples). Please start again.")
            return
        u = session.process(frame, self._active)
        info = ViewInfo(u.hint, u.hold, u.state)
        self._send(frame, u.faces, info, u, must=u.state in ("captured", "done"))
        if u.done:
            vectors, model_id = list(session.vectors), session.model_id
            self._drop_task()
            self.captured.emit(vectors, model_id)

    def _tick_trial(self, frame: Frame) -> None:
        self._advance()
        trial = self._trial
        faces = self._part("detector").detect(frame)
        result = trial.process(frame, faces)
        if result is None and self._active > TRIAL_TIMEOUT:
            result = trial.expired()
        state = "multiple" if len(faces) > 1 else "holding" if trial.streak else "waiting"
        self._send(frame, faces, ViewInfo(trial.hint, min(1.0, trial.streak / trial.need), state))
        if result is not None:
            self._drop_task()
            self.trial_done.emit(result)
