"""Core data types shared by all modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

import numpy as np

# H x W x 3, BGR, uint8 (sources convert gray/IR to 3 channels)
Frame = np.ndarray


@dataclass(frozen=True)
class FaceBox:
    """A detected face: bounding box, detector score and 5 landmarks (5 x 2) for alignment."""

    x: int
    y: int
    w: int
    h: int
    score: float
    landmarks: np.ndarray


@dataclass(frozen=True)
class Embedding:
    """A 1-D float32, L2-normalised face vector tagged with the model that produced it."""

    vector: np.ndarray
    model_id: str


def normalize_batches(batches: object, total: int) -> list[int]:
    """`batches` if it is a list of positive ints adding up to `total`, else everything as one batch."""
    if isinstance(batches, list) and all(type(n) is int and n > 0 for n in batches) and sum(batches) == total:
        return list(batches)
    return [total] if total else []


@dataclass
class FaceTemplateSet:
    """All enrolled embeddings for one user, bound to one embedder model."""

    user: str
    model_id: str
    embeddings: list[np.ndarray]
    created: datetime
    format_version: int = 1
    # Sample counts in order: the first enrollment (base), then each added batch. Always adds up.
    batches: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.batches = normalize_batches(self.batches, len(self.embeddings))


class Outcome(Enum):
    MATCH = "match"
    NO_MATCH = "no_match"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    ERROR = "error"


@dataclass(frozen=True)
class AuthResult:
    """Result of one modality (or of the orchestrator)."""

    modality: str
    outcome: Outcome
    score: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class AuthRequest:
    """One authentication attempt. `deadline` is a time.monotonic() value."""

    user: str
    service: str
    deadline: float
