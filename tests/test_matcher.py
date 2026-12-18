from datetime import UTC, datetime

import numpy as np
import pytest

from bioauth.core.types import Embedding, FaceTemplateSet
from bioauth.face.matcher import DEFAULT_THRESHOLD, best_score, cosine


def tpl(vs):
    return FaceTemplateSet("u", "m", [np.asarray(v, dtype=np.float32) for v in vs], datetime.now(UTC))


def test_cosine_basic():
    assert cosine(np.array([1, 0]), np.array([1, 0])) == pytest.approx(1.0)
    assert cosine(np.array([1, 0]), np.array([0, 1])) == pytest.approx(0.0)
    assert cosine(np.array([1, 0]), np.array([-1, 0])) == pytest.approx(-1.0)


def test_zero_vector():
    assert cosine(np.zeros(2), np.array([1, 0])) == 0.0
    assert best_score(Embedding(np.zeros(2, dtype=np.float32), "m"), tpl([[1, 0]])) == 0.0


def test_best_is_max():
    t = tpl([[0, 1], [1, 0], [-1, 0]])
    assert best_score(Embedding(np.array([1, 0], dtype=np.float32), "m"), t) == pytest.approx(1.0)


def test_dimension_mismatch():
    with pytest.raises(ValueError):
        best_score(Embedding(np.ones(3, dtype=np.float32), "m"), tpl([[1, 0]]))


def test_threshold():
    from bioauth.core.config import FaceCfg

    assert DEFAULT_THRESHOLD == FaceCfg().match_threshold == 0.50
