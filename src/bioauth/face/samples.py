"""Sample checks, batches and the cap (LLD 13).

A template is a base batch (the first enrollment) followed by the batches added later. Kept free of
camera and detector code, because the root helper runs these checks on input from an unprivileged process.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from bioauth.core.errors import BioauthError
from bioauth.core.types import FaceTemplateSet, normalize_batches
from bioauth.face.matcher import cosine

BATCH = 8
MAX_SAMPLES = 24
MAX_DIM = 4096
UNIT_TOLERANCE = 1e-3
MAX_PAIR_COSINE = 0.995  # above this two samples are the same picture
SAME_PERSON_MIN = 0.363  # SFace's published verification threshold


class EnrollmentError(BioauthError):
    """Enrollment could not collect or accept enough good samples."""


def _vector(v: object) -> np.ndarray:
    """One untrusted vector as a finite, unit-length float32 array."""
    bad = EnrollmentError("samples are not valid face vectors")
    if isinstance(v, np.ndarray):
        if v.ndim != 1 or v.dtype.kind != "f":
            raise bad
    elif not isinstance(v, list):
        raise bad
    if not 0 < len(v) <= MAX_DIM:
        raise EnrollmentError("samples have an unsupported size")
    if isinstance(v, list) and not all(type(x) in (float, int) for x in v):
        raise bad
    try:
        a = np.asarray(v, dtype=np.float64)
    except (OverflowError, ValueError, TypeError):
        raise bad from None
    # The magnitude test comes before the norm, so that huge values cannot overflow it.
    if not np.isfinite(a).all() or np.abs(a).max() > 1 + UNIT_TOLERANCE:
        raise bad
    if abs(float(np.linalg.norm(a)) - 1.0) > UNIT_TOLERANCE:
        raise bad
    return a.astype(np.float32)


def check_batch(
    vectors: object,
    model_id: object,
    expected_model_id: str,
    existing: FaceTemplateSet | None = None,
    *,
    size: int = BATCH,
) -> list[np.ndarray]:
    """Validate a new batch of untrusted `vectors`, returned as float32 arrays, or raise EnrollmentError.

    With `existing`, the batch must use its model and dimension and show the same person."""
    if not isinstance(model_id, str) or model_id != expected_model_id:
        raise EnrollmentError("samples were made with a different face model")
    if not isinstance(vectors, list) or len(vectors) != size or not vectors:
        raise EnrollmentError(f"expected exactly {size} samples")
    out = [_vector(v) for v in vectors]
    first = out[0]
    if any(v.shape != first.shape for v in out):
        raise EnrollmentError("samples differ in size")
    for i, a in enumerate(out):
        if any(cosine(a, b) > MAX_PAIR_COSINE for b in out[i + 1 :]):
            raise EnrollmentError("some samples are duplicates")
        if not cosine(a, first) >= SAME_PERSON_MIN:
            raise EnrollmentError("the samples show different people")
    if existing is not None:
        if existing.model_id != expected_model_id:
            raise EnrollmentError("the enrolled samples use a different face model; enroll again")
        if not existing.embeddings or any(e.shape != first.shape for e in existing.embeddings):
            raise EnrollmentError("the enrolled samples don't fit this model; enroll again")
        if not any(cosine(first, e) >= SAME_PERSON_MIN for e in existing.embeddings):
            raise EnrollmentError("these samples don't match the enrolled person")
    return out


def require_room(existing: FaceTemplateSet, size: int = BATCH) -> None:
    """Raise if dropping every added batch still leaves no room for `size` more samples."""
    batches = normalize_batches(existing.batches, len(existing.embeddings))
    if batches and batches[0] + size > MAX_SAMPLES:
        raise EnrollmentError(
            f"the first enrollment already holds {batches[0]} of at most {MAX_SAMPLES} samples; "
            "enroll again instead of adding"
        )


def merge(
    existing: FaceTemplateSet | None,
    batch: list[np.ndarray],
    *,
    user: str,
    model_id: str,
    now: datetime,
) -> FaceTemplateSet:
    """`existing` plus `batch` (both already checked), dropping the oldest added batches over the cap.

    The base batch is never dropped. Pass `existing=None` to start a new set."""
    if existing is None:
        return FaceTemplateSet(user, model_id, list(batch), now, batches=[len(batch)])
    if existing.model_id != model_id:
        raise EnrollmentError("the enrolled samples use a different face model; enroll again")
    require_room(existing, len(batch))
    vectors = list(existing.embeddings)
    batches = list(normalize_batches(existing.batches, len(vectors)))
    base = batches[0] if batches else 0
    vectors += batch
    batches.append(len(batch))
    while len(vectors) > MAX_SAMPLES:
        del vectors[base : base + batches[1]]
        del batches[1]
    return FaceTemplateSet(user, model_id, vectors, now, batches=batches)
