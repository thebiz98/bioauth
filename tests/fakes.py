"""Test doubles for the bioauth interfaces. No hardware, no models, no root needed."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence

import numpy as np

from bioauth.core.errors import DeviceUnavailable
from bioauth.core.types import (
    AuthRequest,
    AuthResult,
    Embedding,
    FaceBox,
    FaceTemplateSet,
    Frame,
    Outcome,
)


def make_frame(value: int = 128, h: int = 48, w: int = 64) -> Frame:
    """A uniform BGR uint8 frame; `value` is its brightness."""
    return np.full((h, w, 3), value, dtype=np.uint8)


def frontal_landmarks(x: float, y: float, w: float, h: float) -> np.ndarray:
    """5x2 YuNet-ordered landmarks for a frontal face inside the box (yaw 0, pitch 0.5)."""
    pts = [(0.3, 0.35), (0.7, 0.35), (0.5, 0.55), (0.35, 0.75), (0.65, 0.75)]
    return np.array([(x + fx * w, y + fy * h) for fx, fy in pts], dtype=np.float32)


def pose_landmarks(
    x: float, y: float, w: float, h: float, yaw: float = 0.0, pitch: float = 0.5
) -> np.ndarray:
    """Like `frontal_landmarks`, with the nose placed to give this yaw and pitch."""
    lm = frontal_landmarks(x, y, w, h)
    lm[2] = (x + (0.5 + 0.4 * yaw) * w, y + (0.35 + 0.4 * pitch) * h)
    return lm


def make_box(
    x: int = 10,
    y: int = 10,
    w: int = 30,
    h: int = 30,
    score: float = 0.99,
    landmarks: np.ndarray | None = None,
) -> FaceBox:
    """A face box; by default frontal and 47% of the default 64-px-wide fake frame."""
    lm = frontal_landmarks(x, y, w, h) if landmarks is None else landmarks
    return FaceBox(x, y, w, h, score, lm)


class FakeCamera:
    """FrameSource yielding a scripted list of frames (None = transient miss).

    After the script is exhausted `read()` returns `repeat_last` (the last item) or None.
    Records `open_calls`, `close_calls` and `read_calls`; `fail_open=True` raises DeviceUnavailable.
    """

    def __init__(
        self, frames: Sequence[Frame | None] = (), fail_open: bool = False, repeat_last: bool = False
    ):
        self.frames = list(frames)
        self.fail_open = fail_open
        self.repeat_last = repeat_last
        self.open_calls = 0
        self.close_calls = 0
        self.read_calls = 0
        self.is_open = False

    def open(self) -> None:
        self.open_calls += 1
        if self.fail_open:
            raise DeviceUnavailable("fake camera unavailable")
        self.is_open = True

    def read(self) -> Frame | None:
        self.read_calls += 1
        if self.read_calls <= len(self.frames):
            return self.frames[self.read_calls - 1]
        if self.repeat_last and self.frames:
            return self.frames[-1]
        return None

    def close(self) -> None:
        self.close_calls += 1
        self.is_open = False


class FakeDetector:
    """FaceDetector returning one scripted face list per call; empty list once exhausted
    (or the last list again if `repeat_last`)."""

    def __init__(self, results: Sequence[list[FaceBox]] = (), repeat_last: bool = False):
        self.results = list(results)
        self.repeat_last = repeat_last
        self.calls = 0

    def detect(self, frame: Frame) -> list[FaceBox]:
        self.calls += 1
        if self.calls <= len(self.results):
            return list(self.results[self.calls - 1])
        if self.repeat_last and self.results:
            return list(self.results[-1])
        return []


class FakeEmbedder:
    """FaceEmbedder returning scripted vectors (L2-normalised on the way out).

    Past the end of the script the last vector is repeated."""

    def __init__(self, vectors: Sequence[Sequence[float]] = ((1.0, 0.0),), model_id: str = "fake-model"):
        self.vectors = [np.asarray(v, dtype=np.float32) for v in vectors]
        self.model_id = model_id
        self.calls = 0

    def embed(self, frame: Frame, face: FaceBox) -> Embedding:
        v = self.vectors[min(self.calls, len(self.vectors) - 1)]
        self.calls += 1
        n = float(np.linalg.norm(v))
        return Embedding(v / n if n else v, self.model_id)


class FakeLiveness:
    """LivenessChecker returning scripted scores (the last repeats). An Exception item is raised.

    `calls` records, per `score()`, the samples received (frames as given, so copy-sensitive tests can
    inspect them); `on_score` runs at the start of each call."""

    def __init__(self, scores: Sequence[float | Exception] = (1.0,), on_score=None):  # noqa: ANN001
        self.scores = list(scores)
        self.on_score = on_score
        self.calls: list[list[tuple[Frame, FaceBox]]] = []

    def score(self, samples: Sequence[tuple[Frame, FaceBox]]) -> float:
        i = min(len(self.calls), len(self.scores) - 1)
        self.calls.append(list(samples))
        if self.on_score is not None:
            self.on_score()
        v = self.scores[i]
        if isinstance(v, Exception):
            raise v
        return v


class FakeModality:
    """Modality with a fixed `result`. If `delay` > 0 it sleeps in small steps, returning
    CANCELLED when `cancel` is set or TIMEOUT when `req.deadline` passes. Records `calls`."""

    def __init__(
        self,
        name: str = "fake",
        available: bool = True,
        enrolled: bool = True,
        result: Outcome | AuthResult = Outcome.MATCH,
        delay: float = 0.0,
    ):
        self.name = name
        self.available = available
        self.enrolled = enrolled
        self.result = result
        self.delay = delay
        self.calls: list[AuthRequest] = []

    def is_available(self) -> bool:
        return self.available

    def is_enrolled(self, user: str) -> bool:
        return self.enrolled

    def authenticate(self, req: AuthRequest, cancel: threading.Event) -> AuthResult:
        self.calls.append(req)
        end = time.monotonic() + self.delay
        while time.monotonic() < end:
            if cancel.is_set():
                return AuthResult(self.name, Outcome.CANCELLED)
            if time.monotonic() >= req.deadline:
                return AuthResult(self.name, Outcome.TIMEOUT)
            time.sleep(0.005)
        if isinstance(self.result, AuthResult):
            return self.result
        return AuthResult(self.name, self.result, score=1.0 if self.result is Outcome.MATCH else None)


class MemoryStore:
    """Dict-backed TemplateStore."""

    def __init__(self) -> None:
        self.data: dict[str, FaceTemplateSet] = {}

    def load(self, user: str) -> FaceTemplateSet | None:
        return self.data.get(user)

    def save(self, tpl: FaceTemplateSet) -> None:
        self.data[tpl.user] = tpl

    def delete(self, user: str) -> None:
        self.data.pop(user, None)


class FakeClock:
    """Manual monotonic clock; `tick` seconds pass on every call to `__call__`; `sleep` advances too."""

    def __init__(self, start: float = 0.0, tick: float = 0.01):
        self.now = start
        self.tick = tick

    def __call__(self) -> float:
        self.now += self.tick
        return self.now

    def sleep(self, s: float) -> None:
        self.now += s


def make_noise_frame(h: int = 48, w: int = 64, seed: int = 0) -> Frame:
    """A textured (sharp) BGR frame with mean brightness near 128."""
    rng = np.random.default_rng(seed)
    return rng.integers(60, 196, size=(h, w, 3), dtype=np.uint8)
