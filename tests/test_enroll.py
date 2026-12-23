import numpy as np
import pytest

from bioauth.core.config import FaceCfg
from bioauth.core.errors import BioauthError, DeviceUnavailable
from bioauth.core.types import FaceTemplateSet
from bioauth.face.enroll import STEPS, EnrollLimits, EnrollmentError, EnrollSession, enroll
from tests.fakes import (
    FakeCamera,
    FakeClock,
    FakeDetector,
    FakeEmbedder,
    MemoryStore,
    make_box,
    make_frame,
    make_noise_frame,
    pose_landmarks,
)

SHARP = make_noise_frame()


def vec(i, dim=12):
    """Same person (cosine to vec(0) is 0.71, above SAME_PERSON_MIN), no two near-duplicates."""
    v = np.zeros(dim)
    v[0] = 1.0
    if i:
        v[i] = 1.0
    return v


VECS = [vec(i) for i in range(10)]
STRANGER = vec(0)[::-1]  # orthogonal to every sample above


def face(yaw=0.0, pitch=0.5, w=30):
    return make_box(5, 5, w, w, landmarks=pose_landmarks(5, 5, w, w, yaw, pitch))


# A face that satisfies each step, given a neutral first sample.
GOOD = {
    "straight": face(),
    "left": face(yaw=0.1),
    "right": face(yaw=-0.1),
    "up": face(pitch=0.43),
    "down": face(pitch=0.57),
    "closer": face(w=35),
    "back": face(w=26),
    "smile": face(),
}


class Driver:
    """Feed one frame at a time to a session, 0.1 s apart."""

    def __init__(self, vectors=VECS, **kw):
        self.det = FakeDetector([[]], repeat_last=True)
        self.emb = FakeEmbedder(vectors)
        kw.setdefault("limits", EnrollLimits())
        self.s = EnrollSession(self.det, self.emb, **kw)
        self.now = 100.0

    def step(self, *faces, frame=SHARP, dt=0.1):
        self.now += dt
        self.det.results = [list(faces)]
        return self.s.process(frame, self.now)

    def hold(self, *faces, seconds=1.0, **kw):
        """Frames until a capture, at most `seconds` after the first."""
        u = self.step(*faces, **kw)
        for _ in range(round(seconds * 10)):
            if u.captured:
                break
            u = self.step(*faces, **kw)
        return u

    def upto(self, key):
        """Capture every step before `key`."""
        for s in STEPS:
            if s.key == key:
                return self
            assert self.hold(GOOD[s.key]).captured, s.key
        return self


def test_every_step_then_done():
    d = Driver()
    for i, step in enumerate(STEPS):
        u = d.step(GOOD[step.key])
        assert (u.step, u.total, u.title, u.state, u.hint) == (i, 8, step.title, "holding", "hold still")
        u = d.hold(GOOD[step.key])
        assert u.captured and u.step == i + 1
    assert u.done and u.state == "done" and d.s.done and len(d.s.vectors) == 8
    assert d.s.model_id == "fake-model" and not d.step(face()).captured and len(d.s.vectors) == 8


@pytest.mark.parametrize(
    "key,bad,hint",
    [
        ("left", face(), "turn a little more to your left"),
        ("left", face(yaw=-0.1), "turn a little more to your left"),
        ("right", face(yaw=0.1), "turn a little more to your right"),
        ("up", face(pitch=0.57), "raise your chin a little more"),
        ("down", face(pitch=0.43), "lower your chin a little more"),
        ("closer", face(w=31), "move closer"),
        ("closer", face(yaw=0.1, w=35), "turn a little back to your right"),
        ("back", face(w=30), "move back a little"),
        ("back", face(yaw=-0.1, w=26), "turn a little back to your left"),
        ("smile", face(yaw=0.1), "turn a little back to your right"),
    ],
)
def test_step_targets(key, bad, hint):
    d = Driver().upto(key)
    n = len(d.s.vectors)
    u = d.hold(bad, seconds=2)
    assert u.state == "waiting" and u.hint == hint and len(d.s.vectors) == n
    assert d.hold(GOOD[key]).captured


def test_first_step_needs_unloosened_limits():
    d = Driver()
    for bad, hint in [
        (face(yaw=0.2), "turn a little back to your right"),
        (face(pitch=0.3), "lower your chin a little"),
        (face(pitch=0.8), "raise your chin a little"),
    ]:
        assert d.hold(bad, seconds=2).hint == hint
    assert d.hold(bad, seconds=20).state == "waiting" and not d.s.vectors  # never relaxed


def test_targets_are_relative_to_neutral():
    d = Driver()
    assert d.hold(face(yaw=0.1)).captured  # neutral is turned a little
    assert not d.hold(face(yaw=0.1), seconds=2).captured
    assert d.hold(face(yaw=0.17)).captured


@pytest.mark.parametrize(
    "bad,hint",
    [
        (face(yaw=0.4), "turn a little back to your right"),
        (face(w=8), "move closer"),
        (None, "I can't see your face"),
    ],
)
def test_gates_apply_to_later_steps_even_when_relaxed(bad, hint):
    d = Driver().upto("left")
    u = d.hold(*([bad] if bad else []), seconds=15)
    assert u.hint == hint and len(d.s.vectors) == 1


def test_too_dark():
    d = Driver()
    u = d.hold(face(), seconds=2, frame=make_frame(5))
    assert u.hint == "too dark" and u.faces == [] and not d.s.vectors


def test_hold_grace_and_reset():
    d = Driver()
    d.step(face())
    assert d.step(face(), dt=0.5).hold == pytest.approx(0.5)
    assert d.step(dt=0.1).state == "waiting"  # short glitch
    assert d.step(face(), dt=0.1).hold == pytest.approx(0.7)
    d.step(dt=0.2)
    assert d.step(dt=0.2).hold == 0.0  # off target longer than the grace
    u = d.step(face())
    assert u.hold == 0.0 and not u.captured
    assert not d.step(face(), dt=0.9).captured
    assert d.step(face(), dt=0.1).captured


def test_long_stall_restarts_hold():
    d = Driver()
    d.step(face())
    assert d.step(face(), dt=5.0).hold == 0.0 and not d.s.vectors


def test_multiple_faces_reset_hold():
    d = Driver()
    d.hold(face(), seconds=0.8)
    u = d.step(face(), make_box(30, 10))
    assert u.state == "multiple" and u.hint == "one face only" and len(u.faces) == 2 and u.hold == 0.0
    assert d.step(face()).hold == 0.0 and not d.s.vectors


def test_relax_after_a_while():
    d = Driver().upto("left")
    start = d.now
    while not (u := d.step(face())).captured:
        assert d.now - start < 14
    assert u.step == 2 and d.now - start == pytest.approx(13.0, abs=0.3)
    assert not d.hold(face(), seconds=2).captured  # the next step starts strict again


def test_blurry_frame_is_not_captured():
    d = Driver()
    u = d.hold(face(), seconds=2, frame=make_frame(128))
    assert "blurry" in u.hint and u.hold == 1.0 and d.emb.calls == 0
    assert d.step(face()).captured


def test_duplicates_rejected_then_relaxed():
    near = vec(0)
    near[1] = 0.25  # cosine 0.97 to vec(0)
    d = Driver([vec(0), near]).upto("left")
    u = d.hold(GOOD["left"], seconds=5)
    assert u.hint == "move a little, this is too similar" and len(d.s.vectors) == 1
    assert d.hold(GOOD["left"], seconds=8).captured  # 0.97 is within the relaxed 0.985


def test_exact_duplicate_never_accepted():
    d = Driver([vec(0)]).upto("left")
    assert not d.hold(GOOD["left"], seconds=30).captured and len(d.s.vectors) == 1


@pytest.mark.parametrize("other", [STRANGER, np.full(12, np.nan), np.zeros(12)])
def test_second_person_or_bad_embedding_rejected(other):
    d = Driver([vec(0), other]).upto("left")
    u = d.hold(GOOD["left"], seconds=30)
    assert not u.captured and len(d.s.vectors) == 1
    if np.any(other == 1):
        assert u.hint == "that looks like a different person"


def test_same_person_is_judged_against_the_first_sample():
    a, b = np.array([1.0, 0, 0]), np.array([0.5, 0.87, 0])
    c = np.array([0.0, 1, 0])  # resembles b but not a
    d = Driver([a, b, c]).upto("right")
    assert d.hold(GOOD["right"], seconds=3).hint == "that looks like a different person"


def test_adding_requires_the_enrolled_person():
    existing = [vec(10), vec(11)]
    d = Driver([np.eye(12)[9]], existing=existing)
    assert d.hold(face(), seconds=30).hint == "that looks like a different person" and not d.s.vectors
    d = Driver([vec(1)], existing=existing)
    assert d.hold(face()).captured


def test_adding_rejects_duplicates_of_existing():
    d = Driver([vec(1)], existing=[vec(1)])
    assert d.hold(face(), seconds=3).hint == "move a little, this is too similar"


def test_adding_an_old_lookalike_works_once_relaxed():
    d = Driver([vec(1)], existing=[vec(1)])
    assert not d.hold(face(), seconds=11).captured
    assert d.hold(face(), seconds=2).captured


def test_back_step_stays_reachable_near_the_size_limit():
    # Neutral 14/64 = 0.219: 0.90x of that is below the 0.20 gate, so the target is 0.21 instead.
    d = Driver()
    for step in STEPS[:5]:
        f = GOOD[step.key]
        assert d.hold(make_box(5, 5, 14, 14, landmarks=f.landmarks)).captured
    assert d.hold(face(w=16)).captured
    assert d.step(face(w=14)).hint == "move back a little"
    assert d.hold(face(w=13)).captured


def test_adding_with_wrong_dimension_fails_cleanly():
    d = Driver(existing=[np.ones(3)])
    with pytest.raises(EnrollmentError):
        d.hold(face())


@pytest.mark.parametrize("n", [3, 10])
def test_other_sample_counts_cycle_steps(n):
    d = Driver(n=n)
    for i in range(n):
        assert (u := d.hold(GOOD[STEPS[i % 8].key])).captured
    assert u.done and len(d.s.vectors) == n


def test_limits_from_face_cfg():
    cfg = FaceCfg()
    assert EnrollLimits.from_face_cfg(cfg) == EnrollLimits()
    assert EnrollLimits().min_face_ratio == 0.20


def run(vectors=VECS, n=4, store=None, frames=None, faces=None, **kw):
    """The CLI loop with a face that follows the steps (unless `faces` is fixed)."""
    cam = FakeCamera(frames or [SHARP], repeat_last=True)
    emb = FakeEmbedder(vectors, model_id=kw.pop("model_id", "fake-model"))
    store = store if store is not None else MemoryStore()
    clock = FakeClock(tick=0.1)
    msgs = []

    class Follower:
        def detect(self, frame):
            if faces is not None:
                return faces
            titles = [m for m in msgs if m.startswith("[")]
            title = titles[-1].split("] ", 1)[1] if titles else STEPS[0].title
            return [GOOD[next(s.key for s in STEPS if s.title == title)]]

    tpl = enroll(
        "u", camera=cam, detector=Follower(), embedder=emb, store=store, n=n,
        prompt=msgs.append, clock=clock, sleep=clock.sleep, **kw,
    )  # fmt: skip
    return tpl, cam, store, msgs


def test_cli_loop_collects_saves_and_prints_once():
    tpl, cam, store, msgs = run(n=8)
    assert len(tpl.embeddings) == 8 and tpl.model_id == "fake-model" and store.load("u") is tpl
    assert cam.close_calls == 1
    assert [m for m in msgs if m.startswith("[")] == [f"[{i + 1}/8] {s.title}" for i, s in enumerate(STEPS)]
    assert all(a != b for a, b in zip(msgs, msgs[1:], strict=False))
    assert msgs.count("  hold still") == 8


def test_add_mode_appends():
    store = MemoryStore()
    first, *_ = run(VECS[:2], n=2, store=store)
    tpl, *_ = run(VECS[2:4], n=2, store=store, add=True)
    assert len(tpl.embeddings) == 4
    np.testing.assert_array_equal(tpl.embeddings[0], first.embeddings[0])


def test_add_mode_second_person_does_not_change_store():
    store = MemoryStore()
    first, *_ = run(VECS[:2], n=2, store=store)
    with pytest.raises(EnrollmentError):
        run([STRANGER], n=2, store=store, add=True, timeout=30)
    assert store.load("u") is first


def test_add_mode_model_mismatch_starts_fresh():
    store = MemoryStore()
    run(VECS[:2], n=2, store=store, model_id="old")
    tpl, _, _, msgs = run(VECS[:2], n=2, store=store, add=True)
    assert len(tpl.embeddings) == 2 and tpl.model_id == "fake-model"
    assert any("different model" in m for m in msgs)


@pytest.mark.parametrize(
    "kw",
    [
        {"frames": [make_frame(5)]},  # too dark
        {"frames": [make_frame(128)]},  # blurry
        {"frames": [None]},
        {"faces": [make_box(), make_box(30, 10)]},
        {"faces": [face(yaw=0.67)]},
        {"faces": [face(w=8)]},
        {"faces": [face()]},  # never leaves the first pose: only part of the batch
        {"faces": [face()], "vectors": [vec(0)]},
    ],
)
def test_timeout_does_not_save(kw):
    store = MemoryStore()
    old = FaceTemplateSet("u", "fake-model", [vec(0).astype(np.float32)], None)
    store.save(old)
    with pytest.raises(EnrollmentError, match="timed out"):
        run(n=8, store=store, timeout=10, **kw)
    assert store.load("u") is old


def test_camera_failure():
    class Unplugged(FakeCamera):
        def read(self):
            raise DeviceUnavailable("gone")

    for cam in (FakeCamera(fail_open=True), Unplugged()):
        store = MemoryStore()
        with pytest.raises(BioauthError, match="camera unavailable"):
            enroll("u", camera=cam, detector=FakeDetector(), embedder=FakeEmbedder(), store=store)
        assert not store.data


def test_cli_loop_passes_limits():
    with pytest.raises(EnrollmentError):
        run(n=2, limits=EnrollLimits(min_face_ratio=0.9), timeout=5)


def stored(n, batches=None):
    """A template of `n` copies of the enrolled person."""
    v = vec(0).astype(np.float32)
    return FaceTemplateSet("u", "fake-model", [v] * n, None, batches=batches or [])


def test_new_enrollment_is_one_batch():
    tpl, *_ = run(VECS[:2], n=2)
    assert tpl.batches == [2]


def test_add_over_the_cap_drops_oldest_and_says_so():
    store = MemoryStore()
    store.save(stored(24, [20, 2, 2]))
    tpl, _, _, msgs = run(VECS[1:3], n=2, store=store, add=True)
    assert tpl.batches == [20, 2, 2] and len(tpl.embeddings) == 24
    assert any("dropped" in m and "(2)" in m for m in msgs)


def test_add_without_drop_is_quiet():
    store = MemoryStore()
    store.save(stored(16))
    tpl, _, _, msgs = run(VECS[1:3], n=2, store=store, add=True)
    assert tpl.batches == [16, 2] and not any("dropped" in m for m in msgs)


def test_add_without_room_fails_before_the_camera():
    store = MemoryStore()
    store.save(old := stored(17))
    cam = FakeCamera()
    with pytest.raises(EnrollmentError, match="enroll again"):
        enroll("u", camera=cam, detector=FakeDetector(), embedder=FakeEmbedder(), store=store, add=True)
    assert cam.open_calls == 0 and store.load("u") is old


def test_full_base_can_still_be_replaced():
    store = MemoryStore()
    store.save(stored(24))
    tpl, *_ = run(VECS[:2], n=2, store=store)
    assert tpl.batches == [2]
