"""FaceModality: camera -> detector -> embedder -> matcher, never raises."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from typing import Any

from bioauth.core.config import FaceCfg, GeneralCfg
from bioauth.core.errors import DeviceUnavailable
from bioauth.core.types import AuthRequest, AuthResult, Outcome
from bioauth.face.matcher import best_score
from bioauth.face.pose import estimate_pose, face_ratio, is_frontal
from bioauth.face.quality import too_dark


class FaceModality:
    name = "face"

    def __init__(
        self,
        camera: Any,
        detector: Any,
        embedder: Any,
        store: Any,
        face_cfg: FaceCfg,
        general_cfg: GeneralCfg,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        on_frame: Callable[[dict], None] | None = None,
    ):
        self.camera = camera
        self.detector = detector
        self.embedder = embedder
        self.store = store
        self.face_cfg = face_cfg
        self.general_cfg = general_cfg
        self.clock = clock
        self.sleep = sleep
        self.on_frame = on_frame  # optional per-frame diagnostics hook (plain numbers only)

    def is_available(self) -> bool:
        return True

    def is_enrolled(self, user: str) -> bool:
        try:
            tpl = self.store.load(user)
            return tpl is not None and tpl.model_id == self.embedder.model_id
        except Exception:
            return False

    def _r(self, outcome: Outcome, score: float | None = None, detail: str = "") -> AuthResult:
        return AuthResult(self.name, outcome, score, detail)

    def authenticate(self, req: AuthRequest, cancel: threading.Event) -> AuthResult:
        try:
            tpl = self.store.load(req.user)
            if tpl is None:
                return self._r(Outcome.UNAVAILABLE, detail="not enrolled")
            if tpl.model_id != self.embedder.model_id:
                return self._r(Outcome.UNAVAILABLE, detail="model changed, re-enroll")
        except Exception as e:
            return self._r(Outcome.UNAVAILABLE, detail=f"template: {type(e).__name__}")
        try:
            self.camera.open()
        except DeviceUnavailable:
            return self._r(Outcome.UNAVAILABLE, detail="camera unavailable")
        except Exception as e:
            return self._r(Outcome.ERROR, detail=type(e).__name__)
        try:
            return self._loop(tpl, req, cancel)
        except Exception as e:
            return self._r(Outcome.ERROR, detail=type(e).__name__)
        finally:
            with contextlib.suppress(Exception):
                self.camera.close()

    def _emit(self, **info: Any) -> None:
        if self.on_frame is None:
            return
        with contextlib.suppress(Exception):  # diagnostics must never affect authentication
            self.on_frame(info)

    def _loop(self, tpl: Any, req: AuthRequest, cancel: threading.Event) -> AuthResult:
        cfg = self.face_cfg
        streak = 0
        best: float | None = None
        last_face = self.clock()
        n = dict.fromkeys(("frames", "dark", "noface", "multi", "small", "pose", "scored"), 0)

        def detail() -> str:
            b = f"{best:.2f}" if best is not None else "-"
            return " ".join(f"{k}={v}" for k, v in n.items()) + f" best={b}"

        while not cancel.is_set() and self.clock() < req.deadline:
            frame = self.camera.read()
            if frame is None:
                self.sleep(0.01)  # transient miss; don't spin if the camera doesn't block
                continue
            n["frames"] += 1
            if too_dark(frame, cfg.min_brightness):
                n["dark"] += 1
                self._emit(gate="dark")
                continue
            faces = self.detector.detect(frame)
            if len(faces) != 1:
                streak = 0
                n["noface" if not faces else "multi"] += 1
                self._emit(gate="noface" if not faces else "multi")
                if self.clock() - last_face > self.general_cfg.no_face_abort_seconds:
                    return self._r(Outcome.NO_MATCH, best, "no face " + detail())
                continue
            last_face = self.clock()
            face = faces[0]
            ratio = face_ratio(face, frame)
            pose = estimate_pose(face.landmarks)
            info: dict[str, Any] = {
                "yaw": pose.yaw if pose else None,
                "pitch": pose.pitch if pose else None,
                "face_ratio": ratio,
            }
            if ratio < cfg.min_face_ratio:
                streak = 0
                n["small"] += 1
                self._emit(gate="small", **info)
                continue
            if not is_frontal(pose, cfg.max_yaw, cfg.pitch_min, cfg.pitch_max):
                streak = 0
                n["pose"] += 1
                self._emit(gate="pose", **info)
                continue
            try:
                s = best_score(self.embedder.embed(frame, face), tpl)
            except ValueError:
                return self._r(Outcome.ERROR, detail="embedding mismatch")
            n["scored"] += 1
            self._emit(gate=None, score=s, **info)
            best = s if best is None else max(best, s)
            streak = streak + 1 if s >= cfg.match_threshold else 0
            if streak >= cfg.consecutive_matches:
                return self._r(Outcome.MATCH, s, detail())
        if cancel.is_set():
            return self._r(Outcome.CANCELLED)
        return self._r(Outcome.TIMEOUT, best, detail())
