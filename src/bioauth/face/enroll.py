"""Guided face enrollment: the `EnrollSession` state machine and the CLI loop that drives it (LLD 13)."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from bioauth.core.errors import DeviceUnavailable
from bioauth.core.types import FaceBox, FaceTemplateSet, Frame
from bioauth.face.matcher import cosine
from bioauth.face.pose import FacePose, estimate_pose, face_ratio, is_frontal
from bioauth.face.quality import too_blurry, too_dark
from bioauth.face.samples import (
    BATCH,
    MAX_SAMPLES,
    SAME_PERSON_MIN,
    EnrollmentError,
    check_batch,
    merge,
    require_room,
)

# Laplacian variance of a face crop; sharp 640x480 webcam faces are typically well above this.
DEFAULT_MIN_BLUR_VAR = 30.0
DUPLICATE_COSINE = 0.95
RELAXED_DUPLICATE_COSINE = 0.985

HOLD_SECONDS = 1.0
HOLD_GRACE = 0.25  # leaving the target for no longer than this does not restart the hold
RELAX_AFTER = 12.0  # seconds on one step before any pose inside the limits counts

# Offsets from the neutral pose of the first sample. The image is not mirrored: the user's left is +yaw.
YAW_STEP = 0.06
PITCH_STEP = 0.04
CLOSER_RATIO = 1.12
BACK_RATIO = 0.90

# Enrollment accepts a somewhat wider pose range than unlock, for a little sample variety.
POSE_LOOSEN = 1.5


@dataclass(frozen=True)
class Step:
    key: str
    title: str


STEPS = (
    Step("straight", "look straight at the camera"),
    Step("left", "turn your head slightly to your left"),
    Step("right", "turn your head slightly to your right"),
    Step("up", "raise your chin a little"),
    Step("down", "lower your chin a little"),
    Step("closer", "come a little closer"),
    Step("back", "move back a little"),
    Step("smile", "look straight and smile"),  # a smile can't be detected: neutral pose plus hold
)


@dataclass(frozen=True)
class EnrollLimits:
    """Quality gates for samples. Pose limits are the unlock ones; the session loosens them itself."""

    min_brightness: float = 40
    min_blur_var: float = DEFAULT_MIN_BLUR_VAR
    max_yaw: float = 0.15
    pitch_min: float = 0.35
    pitch_max: float = 0.75
    min_face_ratio: float = 0.20

    @classmethod
    def from_face_cfg(cls, cfg: Any) -> EnrollLimits:
        return cls(
            min_brightness=cfg.min_brightness,
            max_yaw=cfg.max_yaw,
            pitch_min=cfg.pitch_min,
            pitch_max=cfg.pitch_max,
            min_face_ratio=cfg.min_face_ratio,
        )


@dataclass(frozen=True)
class EnrollUpdate:
    """What one frame did. `step` is the 0-based current step (`total` once done)."""

    faces: list[FaceBox]
    step: int
    total: int
    title: str
    hint: str
    hold: float  # 0..1
    state: str  # "waiting" | "holding" | "captured" | "multiple" | "done"
    captured: bool
    done: bool


class EnrollSession:
    """Collects `n` samples of one person, one guided pose at a time.

    Pure state machine: the caller supplies frames and the time. No images are kept."""

    def __init__(
        self,
        detector: Any,
        embedder: Any,
        *,
        limits: EnrollLimits,
        existing: Sequence[np.ndarray] = (),
        n: int = BATCH,
    ):
        self.detector = detector
        self.embedder = embedder
        self.limits = limits
        self.n = n
        self.vectors: list[np.ndarray] = []
        self._existing = list(existing)
        self._neutral: tuple[float, float, float] | None = None  # yaw, pitch, face ratio
        mid = (limits.pitch_min + limits.pitch_max) / 2
        half = (limits.pitch_max - limits.pitch_min) / 2 * POSE_LOOSEN
        self._loose = (limits.max_yaw * POSE_LOOSEN, max(0.0, mid - half), min(1.0, mid + half))
        self._strict = (limits.max_yaw, limits.pitch_min, limits.pitch_max)
        self._step_start: float | None = None
        self._reset_hold()

    @property
    def model_id(self) -> str:
        return self.embedder.model_id

    @property
    def done(self) -> bool:
        return len(self.vectors) >= self.n

    def process(self, frame: Frame, now: float) -> EnrollUpdate:
        if self.done:
            return self._update([], "", "done")
        if self._step_start is None:
            self._step_start = now
        if too_dark(frame, self.limits.min_brightness):
            return self._miss([], "too dark", now)
        faces = self.detector.detect(frame)
        if len(faces) > 1:
            self._reset_hold()
            return self._update(faces, "one face only", "multiple")
        if not faces:
            return self._miss(faces, "I can't see your face", now)
        ratio = face_ratio(faces[0], frame)
        if ratio < self.limits.min_face_ratio:
            return self._miss(faces, "move closer", now)
        pose = estimate_pose(faces[0].landmarks)
        relaxed = now - self._step_start >= RELAX_AFTER
        hint = self._off_target(pose, ratio, relaxed)
        if hint:
            return self._miss(faces, hint, now)

        gap = now - self._last_ok
        if self._hold_start is None or (gap > HOLD_GRACE and (self._missed or gap >= HOLD_SECONDS)):
            self._hold_start = now
        self._last_ok, self._missed = now, False
        if now - self._hold_start < HOLD_SECONDS - 1e-6:
            return self._update(faces, "hold still", "holding", now)

        hint = self._capture(frame, faces[0], relaxed)
        if hint:
            return self._update(faces, hint, "holding", now)
        if self._neutral is None:
            self._neutral = (pose.yaw, pose.pitch, ratio)
        self._step_start = now
        self._reset_hold()
        return self._update(faces, "", "done" if self.done else "captured", captured=True)

    def _off_target(self, pose: FacePose | None, ratio: float, relaxed: bool) -> str:
        """A hint saying what to do, or "" if the pose counts for the current step."""
        first = not self.vectors
        limits = self._strict if first else self._loose
        if pose is None:
            return "look at the camera"
        if not is_frontal(pose, *limits):
            if abs(pose.yaw) > limits[0]:
                return f"turn a little back to your {'right' if pose.yaw > 0 else 'left'}"
            return "lower your chin a little" if pose.pitch < limits[1] else "raise your chin a little"
        if relaxed or self._neutral is None:
            return ""
        yaw, pitch, size = self._neutral
        dyaw, dpitch = pose.yaw - yaw, pose.pitch - pitch
        key = STEPS[len(self.vectors) % len(STEPS)].key
        if key == "left":
            return "" if dyaw >= YAW_STEP else "turn a little more to your left"
        if key == "right":
            return "" if dyaw <= -YAW_STEP else "turn a little more to your right"
        if key == "up":
            return "" if dpitch <= -PITCH_STEP else "raise your chin a little more"
        if key == "down":
            return "" if dpitch >= PITCH_STEP else "lower your chin a little more"
        if abs(dyaw) > YAW_STEP:
            return f"turn a little back to your {'right' if dyaw > 0 else 'left'}"
        if key == "closer" and ratio < size * CLOSER_RATIO:
            return "move closer"
        # Never ask for a distance the size gate would reject.
        if key == "back" and ratio > max(size * BACK_RATIO, self.limits.min_face_ratio * 1.05):
            return "move back a little"
        return ""

    def _capture(self, frame: Frame, face: FaceBox, relaxed: bool) -> str:
        """Add the sample from this frame, or return why it is unusable."""
        if too_blurry(frame, face, self.limits.min_blur_var):
            return "hold still, the picture is blurry"
        vector = self.embedder.embed(frame, face).vector
        if not np.isfinite(vector).all() or not np.any(vector):
            return "hold still"
        try:
            # `not >=` rather than `<`, so that a NaN score can never pass.
            anchors = self.vectors[:1] or self._existing
            if anchors and not any(cosine(vector, a) >= SAME_PERSON_MIN for a in anchors):
                return "that looks like a different person"
            limit = RELAXED_DUPLICATE_COSINE if relaxed else DUPLICATE_COSINE
            # Once relaxed, looking like an older batch is fine; otherwise adding could stall for good.
            others = self.vectors if relaxed else self._existing + self.vectors
            if any(cosine(vector, v) > limit for v in others):
                return "move a little, this is too similar"
        except ValueError as e:
            raise EnrollmentError("stored samples don't fit this model; enroll again without --add") from e
        self.vectors.append(vector)
        return ""

    def _reset_hold(self) -> None:
        self._hold_start: float | None = None
        self._last_ok = 0.0
        self._missed = False

    def _miss(self, faces: list[FaceBox], hint: str, now: float) -> EnrollUpdate:
        """A frame off target: the hold survives only within the grace period."""
        self._missed = True
        if now - self._last_ok > HOLD_GRACE:
            self._hold_start = None
        return self._update(faces, hint, "waiting", now)

    def _update(
        self,
        faces: list[FaceBox],
        hint: str,
        state: str,
        now: float | None = None,
        captured: bool = False,
    ) -> EnrollUpdate:
        hold = 0.0
        if now is not None and self._hold_start is not None:
            hold = min(1.0, max(0.0, (now - self._hold_start) / HOLD_SECONDS))
        step = len(self.vectors)
        title = "done" if self.done else STEPS[step % len(STEPS)].title
        return EnrollUpdate(faces, step, self.n, title, hint, hold, state, captured, self.done)


def enroll(
    user: str,
    *,
    camera: Any,
    detector: Any,
    embedder: Any,
    store: Any,
    limits: EnrollLimits | None = None,
    n: int = BATCH,
    add: bool = False,
    timeout: float = 120,
    prompt: Callable[[str], Any] = print,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Any] = time.sleep,
) -> FaceTemplateSet:
    """Run an `EnrollSession` on the camera; save only if all `n` samples were collected.

    With `add` the new batch joins the existing set under the sample cap (`face/samples.py`)."""
    existing = store.load(user) if add else None
    if existing is not None and existing.model_id != embedder.model_id:
        prompt("Existing template uses a different model; starting fresh.")
        existing = None
    if existing is not None:
        require_room(existing, n)  # before the user poses for nothing
    old = [] if existing is None else existing.embeddings
    session = EnrollSession(detector, embedder, limits=limits or EnrollLimits(), existing=old, n=n)
    deadline = clock() + timeout
    shown_step, shown_hint = -1, ""

    try:
        camera.open()
        try:
            while not session.done:
                now = clock()
                if now >= deadline:
                    raise EnrollmentError(f"timed out with {len(session.vectors)}/{n} samples")
                frame = camera.read()
                if frame is None:
                    sleep(0.01)
                    continue
                u = session.process(frame, now)
                if u.done:
                    break
                if u.step != shown_step:
                    shown_step, shown_hint = u.step, ""
                    prompt(f"[{u.step + 1}/{u.total}] {u.title}")
                if u.hint and u.hint != shown_hint:
                    shown_hint = u.hint
                    prompt(f"  {u.hint}")
        finally:
            with contextlib.suppress(Exception):
                camera.close()
    except DeviceUnavailable as e:
        raise EnrollmentError("camera unavailable") from e

    batch = check_batch(session.vectors, session.model_id, embedder.model_id, existing, size=n)
    tpl = merge(existing, batch, user=user, model_id=session.model_id, now=datetime.now(UTC))
    store.save(tpl)
    dropped = len(old) + len(batch) - len(tpl.embeddings)
    if dropped:
        prompt(f"Sample limit of {MAX_SAMPLES} reached: dropped the oldest added samples ({dropped}).")
    return tpl
