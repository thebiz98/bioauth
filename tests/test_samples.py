import warnings
from datetime import UTC, datetime

import numpy as np
import pytest

from bioauth.core.types import FaceTemplateSet
from bioauth.face.samples import BATCH, MAX_SAMPLES, EnrollmentError, check_batch, merge

NOW = datetime(2030, 1, 1, tzinfo=UTC)
DIM = 64


def unit(i, dim=DIM):
    """Same person (pairwise cosine 0.5), no duplicates."""
    v = np.zeros(dim, dtype=np.float32)
    v[0] = v[i + 1] = 1.0
    return v / np.linalg.norm(v)


def batch(start=0, n=BATCH):
    return [unit(i) for i in range(start, start + n)]


def as_json(vectors):
    return [[float(x) for x in v] for v in vectors]


def tpl(vectors, batches=None, model="m"):
    return FaceTemplateSet("u", model, list(vectors), NOW, batches=batches or [])


def add(existing, start, n=BATCH):
    b = check_batch(as_json(batch(start, n)), "m", "m", existing, size=n)
    return merge(existing, b, user="u", model_id="m", now=NOW)


def test_constants():
    assert (BATCH, MAX_SAMPLES) == (8, 24)


def test_accepts_json_lists_and_arrays():
    for vectors in (as_json(batch()), batch()):
        out = check_batch(vectors, "m", "m")
        assert len(out) == 8 and all(v.dtype == np.float32 and v.shape == (DIM,) for v in out)


def test_cap_drops_oldest_added_batch_and_keeps_base():
    t = add(None, 0)
    assert t.batches == [8]
    t = add(add(t, 8), 16)
    assert t.batches == [8, 8, 8] and len(t.embeddings) == 24
    before = t
    t = add(t, 24)
    assert t.batches == [8, 8, 8] and len(t.embeddings) == 24
    np.testing.assert_array_equal(t.embeddings, batch(0) + batch(16) + batch(24))
    np.testing.assert_array_equal(t.embeddings[:8], add(t, 32).embeddings[:8])
    assert len(before.embeddings) == 24 and before.batches == [8, 8, 8]  # input untouched


def test_several_small_batches_are_dropped_until_it_fits():
    t = tpl(batch(0, 22), [16, 2, 2, 2])
    t = add(t, 30)
    assert t.batches == [16, 8] and len(t.embeddings) == 24


def test_old_template_counts_as_base():
    t = add(tpl(batch(0, 16)), 16)
    assert t.batches == [16, 8]
    assert add(t, 24).batches == [16, 8]


@pytest.mark.parametrize("n", [17, 24, 30])
def test_base_too_large_to_add(n):
    existing = tpl(batch(0, n))
    with pytest.raises(EnrollmentError, match="enroll again"):
        merge(existing, batch(40), user="u", model_id="m", now=NOW)
    assert len(existing.embeddings) == n


def test_merge_refuses_another_model():
    with pytest.raises(EnrollmentError):
        merge(tpl(batch(), model="old"), batch(8), user="u", model_id="m", now=NOW)


@pytest.mark.parametrize(
    "bad", [None, "8", 8, [], [4, 3], [9], [8, 0], [-1, 9], [True, 7], [4.0, 4.0], {8: 1}]
)
def test_malformed_batches_become_one_base(bad):
    assert FaceTemplateSet("u", "m", batch(), NOW, batches=bad).batches == [8]


def test_consistent_batches_are_kept():
    assert tpl(batch(), [3, 5]).batches == [3, 5]


def _with(i, value):
    """A good batch with one vector (or, for i=None, one element) replaced."""
    good = as_json(batch())
    if i is None:
        good[3][5] = value
    else:
        good[i] = value
    return good


def _scaled(f):
    return [float(x) * f for x in unit(3)]


HOSTILE = {
    "none": None,
    "number": 8,
    "string": "x" * 8,
    "dict": {str(i): [1.0] for i in range(8)},
    "tuple": tuple(as_json(batch())),
    "matrix": np.stack(batch()),
    "empty": [],
    "seven": as_json(batch(0, 7)),
    "nine": as_json(batch(0, 9)),
    "vector none": _with(3, None),
    "vector string": _with(3, "a" * DIM),
    "vector dict": _with(3, {"a": 1}),
    "vector number": _with(3, 1.0),
    "vector empty": _with(3, []),
    "all empty": [[]] * 8,
    "nested": _with(3, [[1.0]] * DIM),
    "deep": _with(3, [[[[[[]]]]]]),
    "ragged": _with(3, as_json(batch())[3][:-1]),
    "other dim": _with(0, [1.0]),
    "too long": _with(3, [0.0] * 4097),
    "all too long": [[1.0] + [0.0] * 4096] * 8,
    "element bool": _with(None, True),
    "element string": _with(None, "0.0"),
    "element none": _with(None, None),
    "element list": _with(None, [0.0]),
    "element complex": _with(None, 1j),
    "nan": _with(None, float("nan")),
    "inf": _with(None, float("inf")),
    "-inf": _with(None, float("-inf")),
    "huge int": _with(None, 10**400),
    "big int": _with(None, 2**70),
    "huge float": _with(None, 1e308),
    "all huge": [[1e308] * DIM] * 8,
    "zero": _with(3, [0.0] * DIM),
    "long": _with(3, _scaled(1.01)),
    "short": _with(3, _scaled(0.99)),
    "int array": _with(3, np.eye(DIM, dtype=np.int64)[0]),
    "bool array": _with(3, np.eye(DIM, dtype=bool)[0]),
    "object array": _with(3, np.array([None] * DIM)),
    "2d array": _with(3, unit(3).reshape(1, -1)),
    "0d array": _with(3, np.float32(1.0).reshape(())),
    "nan array": _with(3, np.full(DIM, np.nan, dtype=np.float32)),
    "duplicate": _with(3, as_json(batch())[2]),
    "stranger": _with(3, [0.0] * (DIM - 1) + [1.0]),
}


@pytest.mark.parametrize("name", HOSTILE)
def test_hostile_vectors(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(EnrollmentError) as e:
            check_batch(HOSTILE[name], "m", "m")
    assert "0." not in str(e.value) and len(str(e.value)) < 100


@pytest.mark.parametrize("model", ["other", None, 1, ["m"], np.array(["m", "m"])])
def test_wrong_model(model):
    with pytest.raises(EnrollmentError, match="model"):
        check_batch(as_json(batch()), model, "m")


@pytest.mark.parametrize(
    "existing",
    [
        tpl(batch(), model="old"),
        tpl([np.eye(DIM, dtype=np.float32)[-1]]),  # someone else
        tpl([unit(0, 32)]),  # other dimension
        tpl([]),
    ],
)
def test_existing_set_must_match(existing):
    with pytest.raises(EnrollmentError):
        check_batch(as_json(batch()), "m", "m", existing)


def test_first_sample_needs_only_one_existing_match():
    existing = tpl([np.eye(DIM, dtype=np.float32)[-1], unit(20)])
    assert len(check_batch(as_json(batch()), "m", "m", existing)) == 8
