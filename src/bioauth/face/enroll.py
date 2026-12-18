"""Interactive face enrollment."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from bioauth.core.errors import BioauthError, DeviceUnavailable
from bioauth.core.types import FaceTemplateSet
from bioauth.face.matcher import cosine
from bioauth.face.quality import too_blurry, too_dark

# Laplacian variance of a face crop; sharp 640x480 webcam faces are typically well above this.
DEFAULT_MIN_BLUR_VAR = 30.0
DUPLICATE_COSINE = 0.95

POSES = (
    "look straight at the camera",
    "turn slightly left",
    "turn slightly right",
    "tilt your head up a little",
    "tilt your head down a little",
    "smile",
    "neutral face, move a bit closer",
    "neutral face, move a bit back",
)


class EnrollmentError(BioauthError):
    """Enrollment could not collect enough good samples."""


def enroll(
    user: str,
    *,
    camera: Any,
    detector: Any,
    embedder: Any,
    store: Any,
    n: int = 8,
    add: bool = False,
    min_brightness: float = 40,
    min_blur_var: float = DEFAULT_MIN_BLUR_VAR,
    gap: float = 0.3,
    timeout: float = 60,
    prompt: Callable[[str], Any] = print,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Any] = time.sleep,
) -> FaceTemplateSet:
    existing = store.load(user) if add else None
    vectors: list = []
    if existing is not None:
        if existing.model_id == embedder.model_id:
            vectors = list(existing.embeddings)
        else:
            prompt("Existing template uses a different model; starting fresh.")
    n_old = len(vectors)
    accepted: list = []
    deadline = clock() + timeout
    last_accept = -1e18
    shown = -1

    try:
        camera.open()
    except DeviceUnavailable as e:
        raise EnrollmentError("camera unavailable") from e
    try:
        while len(accepted) < n:
            if clock() >= deadline:
                raise EnrollmentError(f"timed out with {len(accepted)}/{n} samples")
            if shown != len(accepted):
                shown = len(accepted)
                prompt(f"[{shown + 1}/{n}] {POSES[shown % len(POSES)]}")
            if clock() - last_accept < gap:
                sleep(0.01)
                continue
            frame = camera.read()
            if frame is None or too_dark(frame, min_brightness):
                continue
            faces = detector.detect(frame)
            if len(faces) != 1 or too_blurry(frame, faces[0], min_blur_var):
                continue
            emb = embedder.embed(frame, faces[0])
            if any(cosine(emb.vector, v) > DUPLICATE_COSINE for v in vectors + accepted):
                continue
            accepted.append(emb.vector)
            last_accept = clock()
    finally:
        with contextlib.suppress(Exception):
            camera.close()

    tpl = FaceTemplateSet(
        user=user,
        model_id=embedder.model_id,
        embeddings=vectors[:n_old] + accepted,
        created=datetime.now(UTC),
    )
    store.save(tpl)
    return tpl
