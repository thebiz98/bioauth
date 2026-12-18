import threading
from datetime import UTC, datetime

import numpy as np

from bioauth.core.config import FaceCfg, GeneralCfg
from bioauth.core.types import AuthRequest, FaceTemplateSet, Outcome
from bioauth.face.modality import FaceModality
from tests.fakes import (
    FakeCamera,
    FakeClock,
    FakeDetector,
    FakeEmbedder,
    MemoryStore,
    frontal_landmarks,
    make_box,
    make_frame,
)

GOOD = (1.0, 0.0)
BAD = (0.0, 1.0)


def build(vectors, frames=None, faces=None, model="fake-model", enrolled=True, tick=0.01, cfg=None, **cam):
    frames = frames if frames is not None else [make_frame(128)]
    camera = FakeCamera(frames, repeat_last=True, **cam)
    detector = FakeDetector(faces if faces is not None else [[make_box()]], repeat_last=True)
    embedder = FakeEmbedder(vectors, model_id="fake-model")
    store = MemoryStore()
    if enrolled:
        store.save(FaceTemplateSet("u", model, [np.array([1.0, 0.0], dtype=np.float32)], datetime.now(UTC)))
    clock = FakeClock(tick=tick)
    m = FaceModality(camera, detector, embedder, store, cfg or FaceCfg(), GeneralCfg(), clock=clock)
    return m, camera, embedder


def req(deadline=100.0):
    return AuthRequest("u", "svc", deadline)


def run(m, deadline=100.0, cancel=None):
    return m.authenticate(req(deadline), cancel or threading.Event())


def test_match_after_streak():
    m, cam, emb = build([GOOD])
    r = run(m)
    assert r.outcome is Outcome.MATCH and r.score > 0.99
    assert emb.calls == 2  # consecutive_matches default 2
    assert cam.close_calls == 1


def test_streak_reset_by_low_score():
    m, cam, emb = build([GOOD, BAD, GOOD, GOOD])
    assert run(m).outcome is Outcome.MATCH
    assert emb.calls == 4


def test_never_two_consecutive_times_out():
    m, cam, _ = build([GOOD, BAD], tick=0.5)
    r = run(m, deadline=20.0)
    assert r.outcome is Outcome.TIMEOUT
    assert r.score is not None and r.score > 0.99  # best score reported
    assert cam.close_calls == 1


def test_multiple_faces_reset_and_no_match():
    two = [make_box(), make_box(30, 10)]
    m, cam, emb = build([GOOD], faces=[[make_box()], two, [make_box()]], tick=0.01)
    # one face, then two faces (reset), then one face repeated -> still matches eventually
    r = run(m)
    assert r.outcome is Outcome.MATCH
    assert emb.calls == 3  # first, reset, then two more


def test_multiple_faces_only_never_matches():
    m, cam, emb = build([GOOD], faces=[[make_box(), make_box(30, 10)]], tick=0.5)
    r = run(m)
    assert r.outcome is Outcome.NO_MATCH and r.detail.startswith("no face ")
    assert emb.calls == 0


def test_no_face_abort():
    m, cam, _ = build([GOOD], faces=[[]], tick=0.5)
    r = run(m)
    assert r.outcome is Outcome.NO_MATCH and r.detail.startswith("no face ")
    assert cam.close_calls == 1


def test_timeout_no_faces_when_abort_larger():
    m, cam, _ = build([GOOD], faces=[[]], tick=0.5)
    m.general_cfg = GeneralCfg(no_face_abort_seconds=1000)
    r = run(m, deadline=5.0)
    assert r.outcome is Outcome.TIMEOUT and r.score is None
    assert cam.close_calls == 1


def test_cancel():
    m, cam, _ = build([GOOD])
    c = threading.Event()
    c.set()
    r = run(m, cancel=c)
    assert r.outcome is Outcome.CANCELLED
    assert cam.close_calls == 1


def test_camera_unavailable():
    m, cam, _ = build([GOOD], fail_open=True)
    r = run(m)
    assert r.outcome is Outcome.UNAVAILABLE


def test_not_enrolled():
    m, cam, _ = build([GOOD], enrolled=False)
    r = run(m)
    assert r.outcome is Outcome.UNAVAILABLE and cam.open_calls == 0


def test_model_mismatch():
    m, cam, _ = build([GOOD], model="other")
    r = run(m)
    assert r.outcome is Outcome.UNAVAILABLE and "re-enroll" in r.detail
    assert cam.open_calls == 0
    assert not m.is_enrolled("u")


def test_embedder_raises_is_error():
    m, cam, emb = build([GOOD])

    def boom(frame, face):
        raise RuntimeError("secret")

    emb.embed = boom
    r = run(m)
    assert r.outcome is Outcome.ERROR and r.detail == "RuntimeError"
    assert cam.close_calls == 1


def test_detector_raises_is_error():
    m, cam, _ = build([GOOD])
    m.detector.detect = lambda f: 1 / 0
    assert run(m).outcome is Outcome.ERROR
    assert cam.close_calls == 1


def test_dimension_mismatch_is_error():
    m, cam, _ = build([(1.0, 0.0, 0.0)])
    assert run(m).outcome is Outcome.ERROR


def test_store_raises_is_unavailable():
    m, cam, _ = build([GOOD])
    m.store.load = lambda u: 1 / 0
    assert run(m).outcome is Outcome.UNAVAILABLE
    assert not m.is_enrolled("u")


def test_dark_frames_skipped():
    m, cam, emb = build([GOOD], frames=[make_frame(5)] * 3 + [make_frame(128)])
    r = run(m)
    assert r.outcome is Outcome.MATCH
    assert m.detector.calls == 2  # only the bright frames reached the detector


def test_none_frames_skipped():
    m, cam, emb = build([GOOD], frames=[None, None, make_frame(128)])
    assert run(m).outcome is Outcome.MATCH


def test_is_enrolled_and_available():
    m, _, _ = build([GOOD])
    assert m.is_available() and m.is_enrolled("u") and not m.is_enrolled("zzz")
    assert m.name == "face"


def turned_box():
    """Nose pushed toward one eye: yaw well above the 0.15 limit."""
    lm = frontal_landmarks(10, 10, 30, 30)
    lm[2, 0] += 6.0  # eye distance is 12 px -> yaw 0.5
    return make_box(landmarks=lm)


def test_turned_face_never_matches_even_with_high_scores():
    m, cam, emb = build([GOOD], faces=[[turned_box()]], tick=0.05)
    r = run(m, deadline=5.0)
    assert r.outcome is Outcome.TIMEOUT
    assert emb.calls == 0
    assert "pose=" in r.detail and "pose=0" not in r.detail and "scored=0" in r.detail


def test_small_face_never_matches():
    m, cam, emb = build([GOOD], faces=[[make_box(10, 10, 8, 8)]], tick=0.05)
    r = run(m, deadline=5.0)
    assert r.outcome is Outcome.TIMEOUT
    assert emb.calls == 0
    assert "small=0" not in r.detail and "scored=0" in r.detail


def test_degenerate_landmarks_rejected():
    zero = make_box(landmarks=np.zeros((5, 2), dtype=np.float32))
    m, cam, emb = build([GOOD], faces=[[zero]], tick=0.05)
    assert run(m, deadline=5.0).outcome is Outcome.TIMEOUT
    assert emb.calls == 0


def test_turned_frame_resets_streak():
    # good, turned, good, good: the turned frame between must reset the streak
    m, cam, emb = build([GOOD], faces=[[make_box()], [turned_box()], [make_box()], [make_box()]])
    r = run(m)
    assert r.outcome is Outcome.MATCH
    assert emb.calls == 3  # frames 1, 3, 4 scored; frame 2 skipped
    assert "pose=1" in r.detail


def test_detail_counters_and_best_on_timeout_and_no_match():
    m, cam, _ = build([GOOD, BAD], tick=0.5)
    r = run(m, deadline=20.0)
    assert r.outcome is Outcome.TIMEOUT
    assert r.score is not None and r.score > 0.99
    assert "frames=" in r.detail and "scored=" in r.detail and "best=1.00" in r.detail
    m, cam, _ = build([GOOD], faces=[[]], tick=0.5)
    r = run(m)
    assert r.outcome is Outcome.NO_MATCH and "noface=" in r.detail and "best=-" in r.detail


def test_present_but_turned_face_does_not_trigger_no_face_abort():
    m, cam, _ = build([GOOD], faces=[[turned_box()]], tick=0.5)  # abort after 2 s of no face
    r = run(m, deadline=20.0)
    assert r.outcome is Outcome.TIMEOUT  # not NO_MATCH "no face"


def test_on_frame_hook_gets_plain_numbers_and_errors_are_ignored():
    frames = []
    m, cam, _ = build([GOOD], faces=[[turned_box()], [make_box()], [make_box()]])
    m.on_frame = frames.append
    assert run(m).outcome is Outcome.MATCH
    assert frames[0]["gate"] == "pose" and frames[1]["gate"] is None
    assert all(isinstance(v, float | str | type(None)) for f in frames for v in f.values())
    assert frames[1]["score"] > 0.99 and "yaw" in frames[1] and "face_ratio" in frames[1]

    def boom(_):
        raise RuntimeError("x")

    m, cam, _ = build([GOOD])
    m.on_frame = boom
    assert run(m).outcome is Outcome.MATCH
