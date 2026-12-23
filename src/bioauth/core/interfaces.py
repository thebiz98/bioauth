"""Protocols implemented by adapters. Structural typing: adapters need no inheritance."""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Protocol, TypeVar

from bioauth.core.types import (
    AuthRequest,
    AuthResult,
    Embedding,
    FaceBox,
    FaceTemplateSet,
    Frame,
)


class FrameSource(Protocol):
    def open(self) -> None:
        """Open the device. Raises DeviceUnavailable."""
        ...

    def read(self) -> Frame | None:
        """Return the next frame, or None for a transient miss."""
        ...

    def close(self) -> None: ...


class FaceDetector(Protocol):
    def detect(self, frame: Frame) -> list[FaceBox]: ...


class FaceEmbedder(Protocol):
    model_id: str  # e.g. "sface-2021dec"; templates are bound to it

    def embed(self, frame: Frame, face: FaceBox) -> Embedding: ...


class LivenessChecker(Protocol):
    """Tells a live face from a photo or a screen. Runs on the same frames that matched the user."""

    def score(self, samples: Sequence[tuple[Frame, FaceBox]]) -> float:
        """How real the face looks, 0.0 (fake) to 1.0 (live), over a short series, oldest first.

        May raise: an exception, NaN or a value outside [0, 1] never unlocks.
        """
        ...


class TemplateStore(Protocol):
    def load(self, user: str) -> FaceTemplateSet | None: ...

    def save(self, tpl: FaceTemplateSet) -> None: ...

    def delete(self, user: str) -> None: ...


class Modality(Protocol):
    """One way of authenticating. Must check `cancel` and `req.deadline` regularly, never raise."""

    name: str

    def is_available(self) -> bool: ...

    def is_enrolled(self, user: str) -> bool: ...

    def authenticate(self, req: AuthRequest, cancel: threading.Event) -> AuthResult: ...


_S = TypeVar("_S", bound=FrameSource)


@contextmanager
def opened(source: _S) -> Iterator[_S]:
    """`with opened(src) as s:` calls open() then close() in a finally."""
    source.open()
    try:
        yield source
    finally:
        source.close()
