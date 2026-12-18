import numpy as np
import pytest

from bioauth.core.errors import BioauthError
from bioauth.face.enroll import enroll
from tests.fakes import (
    FakeCamera,
    FakeClock,
    FakeDetector,
    FakeEmbedder,
    MemoryStore,
    make_box,
    make_frame,
    make_noise_frame,
)

# mutually non-duplicate unit vectors (cosine < 0.95)
VECS = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (1, 1, 0, 0), (0, 1, 1, 0)]


def run(vectors, n=4, store=None, frames=None, faces=None, **kw):
    cam = FakeCamera(frames or [make_noise_frame()], repeat_last=True)
    det = FakeDetector(faces or [[make_box(5, 5, 30, 30)]], repeat_last=True)
    emb = FakeEmbedder(vectors, model_id=kw.pop("model_id", "fake-model"))
    store = store if store is not None else MemoryStore()
    clock = FakeClock()
    msgs = []
    tpl = enroll(
        "u", camera=cam, detector=det, embedder=emb, store=store, n=n,
        prompt=msgs.append, clock=clock, sleep=clock.sleep, **kw,
    )  # fmt: skip
    return tpl, cam, store, msgs


def test_collects_n_and_saves():
    tpl, cam, store, msgs = run(VECS, n=4)
    assert len(tpl.embeddings) == 4 and tpl.model_id == "fake-model"
    assert store.load("u") is tpl
    assert cam.close_calls == 1
    assert len(msgs) == 4


def test_rejects_duplicates():
    vecs = [(1, 0, 0, 0), (1, 0.01, 0, 0), (1, 0.02, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0)]
    tpl, *_ = run(vecs, n=3)
    assert len(tpl.embeddings) == 3
    m = np.array(tpl.embeddings)
    sims = m @ m.T
    assert (sims[~np.eye(3, dtype=bool)] < 0.95).all()


def test_add_mode_appends():
    store = MemoryStore()
    first, *_ = run(VECS[:2], n=2, store=store)
    tpl, *_ = run([(0, 0, 1, 0), (0, 0, 0, 1)], n=2, store=store, add=True)
    assert len(tpl.embeddings) == 4
    np.testing.assert_array_equal(tpl.embeddings[0], first.embeddings[0])


def test_add_mode_model_mismatch_starts_fresh():
    store = MemoryStore()
    run(VECS[:2], n=2, store=store, model_id="old")
    tpl, _, _, msgs = run(VECS[:2], n=2, store=store, add=True)
    assert len(tpl.embeddings) == 2 and tpl.model_id == "fake-model"
    assert any("different model" in m for m in msgs)


def test_timeout_does_not_save():
    store = MemoryStore()
    cam = FakeCamera([make_frame(5)], repeat_last=True)  # too dark forever
    clock = FakeClock()
    with pytest.raises(BioauthError):
        enroll(
            "u", camera=cam, detector=FakeDetector(), embedder=FakeEmbedder(), store=store,
            timeout=2.0, prompt=lambda s: None, clock=clock, sleep=clock.sleep,
        )  # fmt: skip
    assert store.load("u") is None and cam.close_calls == 1


def test_blurry_and_multiface_rejected():
    with pytest.raises(BioauthError):
        run(VECS, n=2, frames=[make_frame(128)], timeout=2.0)  # uniform = blurry
    two = [make_box(), make_box(30, 10)]
    with pytest.raises(BioauthError):
        run(VECS, n=2, faces=[two], timeout=2.0)


def test_camera_failure():
    cam = FakeCamera(fail_open=True)
    with pytest.raises(BioauthError):
        enroll(
            "u",
            camera=cam,
            detector=FakeDetector(),
            embedder=FakeEmbedder(),
            store=MemoryStore(),
            prompt=print,
        )


def test_gap_respected():
    tpl, *_ = run(VECS, n=3, gap=1.0, timeout=60)
    assert len(tpl.embeddings) == 3


def test_enroll_skips_turned_and_small_faces():
    from tests.fakes import frontal_landmarks

    lm = frontal_landmarks(5, 5, 30, 30)
    lm[2, 0] += 8  # eye distance 12 -> yaw 0.67, beyond even the loosened limit
    turned = make_box(5, 5, 30, 30, landmarks=lm)
    small = make_box(5, 5, 8, 8)
    for bad in (turned, small):
        with pytest.raises(BioauthError):
            run(VECS, n=2, faces=[[bad]], timeout=2)


def test_enroll_accepts_mildly_turned_within_loosened_limit():
    from tests.fakes import frontal_landmarks

    lm = frontal_landmarks(5, 5, 30, 30)
    lm[2, 0] += 2.4  # yaw 0.2: over 0.15 but within 0.15 * 1.5
    tpl, *_ = run(VECS, n=2, faces=[[make_box(5, 5, 30, 30, landmarks=lm)]])
    assert len(tpl.embeddings) == 2
