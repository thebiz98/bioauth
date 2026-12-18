"""Cosine matching of an embedding against an enrolled template set."""

from __future__ import annotations

import numpy as np

from bioauth.core.types import Embedding, FaceTemplateSet

DEFAULT_THRESHOLD = 0.50  # keep in step with FaceCfg.match_threshold


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity; 0.0 if either vector is zero. ValueError on shape mismatch."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("embedding dimension mismatch")
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def best_score(e: Embedding, tpl: FaceTemplateSet) -> float:
    """Max cosine over enrolled vectors. Raises ValueError on dimension mismatch or empty set."""
    if not tpl.embeddings:
        raise ValueError("empty template set")
    return max(cosine(e.vector, v) for v in tpl.embeddings)
