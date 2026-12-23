import threading
from datetime import UTC, datetime

import numpy as np
import pytest

from bioauth.core.config import FaceCfg, GeneralCfg, LivenessCfg
from bioauth.core.types import AuthRequest, FaceTemplateSet, Outcome
from bioauth.face.modality import FaceModality
from tests.fakes import (
    FakeCamera,
    FakeClock,
    FakeDetector,
    FakeEmbedder,
    FakeLiveness,
    MemoryStore,
    frontal_landmarks,
    make_box,
    make_frame,
)

GOOD = (1.0, 0.0)
BAD = (0.0, 1.0)


NO_LIVE = FaceCfg(liveness=LivenessCfg(enabled=False))


def build(
    vectors,
    frames=None,
    faces=None,
    model="fake-model",
    enrolled=True,
    tick=0.01,
    cfg=None,
    liveness=None,
    **cam,
):
    frames = frames if frames is not None else [make_frame(128)]
    camera = FakeCamera(frames, repeat_last=True, **cam)
    detector = FakeDetector(faces if faces is not None else [[make_box()]], repeat_last=True)
    embedder = FakeEmbedder(vectors, model_id="fake-model")
    store = MemoryStore()
    if enrolled:
        store.save(FaceTemplateSet("u", model, [np.array([1.0, 0.0], dtype=np.float32)], datetime.now(UTC)))
    clock = FakeClock(tick=tick)
    m = FaceModality(
        camera, detector, embedder, store, cfg or NO_LIVE, GeneralCfg(), clock=clock, liveness=liveness
    )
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


def test_detail_names_the_camera_used_if_known():
    for vectors, outcome in (([GOOD], Outcome.MATCH), ([BAD], Outcome.TIMEOUT)):
        m, cam, _ = build(vectors)
        assert "cam=" not in run(m, deadline=1.0).detail
        m, cam, _ = build(vectors)
        cam.position = 2
        r = run(m, deadline=1.0)
        assert r.outcome is outcome and r.detail.endswith(" cam=2")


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


# ------------------------------------------------------------------ liveness


def live_cfg(**kw):
    return FaceCfg(liveness=LivenessCfg(**kw))


def blive(live, vectors=(GOOD,), cfg=None, **kw):
    return build(list(vectors), cfg=cfg or live_cfg(), liveness=live, **kw)


def test_live_face_matches_and_reports_live_score():
    live = FakeLiveness([0.99])
    m, _, _ = blive(live)
    r = run(m)
    assert r.outcome is Outcome.MATCH and r.score > 0.99 and "live=0.99" in r.detail
    assert len(live.calls) == 1 and len(live.calls[0]) == 5  # frames=5 wins over consecutive_matches=2


def test_spoof_is_rejected_after_max_failures():
    live = FakeLiveness([0.10])
    m, cam, _ = blive(live)
    r = run(m)
    assert r.outcome is Outcome.NO_MATCH and r.detail.startswith("spoof suspected")
    assert "live=0.10" in r.detail and len(live.calls) == 2 and cam.close_calls == 1
    assert r.score is not None and r.score > 0.99  # the face score, not the liveness score


def test_one_failure_then_success():
    live = FakeLiveness([0.2, 0.99])
    m, _, emb = blive(live)
    r = run(m)
    assert r.outcome is Outcome.MATCH and len(live.calls) == 2
    assert emb.calls == 10  # the streak restarts after a failure: 5 + 5 frames


def test_max_failures_one():
    m, _, _ = blive(FakeLiveness([0.2, 0.99]), cfg=live_cfg(max_failures=1))
    assert run(m).outcome is Outcome.NO_MATCH


@pytest.mark.parametrize(
    ("value", "detail"),
    [
        (RuntimeError("boom"), "liveness error: RuntimeError"),
        (float("nan"), "liveness score invalid"),
        (float("inf"), "liveness score invalid"),
        (1.5, "liveness score invalid"),
        (-0.1, "liveness score invalid"),
        ("0.99", "liveness score invalid"),
    ],
)
def test_bad_liveness_result_is_error(value, detail):
    m, cam, _ = blive(FakeLiveness([value]))
    r = run(m)
    assert r.outcome is Outcome.ERROR and r.detail == detail and cam.close_calls == 1


def test_enabled_without_checker_is_error():
    m, cam, emb = blive(None)
    r = run(m)
    assert r.outcome is Outcome.ERROR and r.detail == "liveness checker missing"
    assert emb.calls == 0 and cam.open_calls == 0


def test_disabled_ignores_checker_and_detail():
    live = FakeLiveness([0.0])
    m, _, emb = build([GOOD], cfg=live_cfg(enabled=False), liveness=live)
    r = run(m)
    assert r.outcome is Outcome.MATCH and emb.calls == 2 and not live.calls and "live=" not in r.detail


def test_detail_has_live_dash_before_first_check():
    m, _, _ = blive(FakeLiveness([0.99]), vectors=[GOOD, BAD], tick=0.5)
    r = run(m, deadline=20.0)
    assert r.outcome is Outcome.TIMEOUT and r.detail.endswith("live=-")


def test_checker_gets_exactly_the_matching_frames_in_order():
    frames = [make_frame(100 + i) for i in range(8)]
    live = FakeLiveness([0.99])
    m, _, _ = blive(live, frames=frames, cfg=live_cfg(frames=3), vectors=[GOOD])
    assert run(m).outcome is Outcome.MATCH
    # consecutive_matches=2, frames=3 -> need 3 matching frames; they are the first three
    assert [int(f[0, 0, 0]) for f, _ in live.calls[0]] == [100, 101, 102]


def test_only_the_last_frames_are_sent():
    frames = [make_frame(100 + i) for i in range(8)]
    live = FakeLiveness([0.99])
    cfg = FaceCfg(consecutive_matches=5, liveness=LivenessCfg(frames=2))
    m, _, _ = blive(live, frames=frames, cfg=cfg)
    assert run(m).outcome is Outcome.MATCH
    assert [int(f[0, 0, 0]) for f, _ in live.calls[0]] == [103, 104]  # streak of 5, last 2 sent


def test_non_matching_and_no_face_frames_clear_samples():
    frames = [make_frame(100 + i) for i in range(10)]
    faces = [[make_box()], [make_box()], [], [make_box()], [make_box()], [make_box()], [make_box()]]
    live = FakeLiveness([0.99])
    # frame 2 has no face; frame 3.. start a new streak (the bad vector below breaks nothing else)
    m, _, _ = blive(live, frames=frames, faces=faces, cfg=live_cfg(frames=3))
    assert run(m).outcome is Outcome.MATCH
    assert [int(f[0, 0, 0]) for f, _ in live.calls[0]] == [103, 104, 105]


def test_low_face_score_clears_samples():
    frames = [make_frame(100 + i) for i in range(10)]
    live = FakeLiveness([0.99])
    m, _, _ = blive(live, vectors=[GOOD, GOOD, BAD, GOOD, GOOD, GOOD], frames=frames, cfg=live_cfg(frames=3))
    assert run(m).outcome is Outcome.MATCH
    assert [int(f[0, 0, 0]) for f, _ in live.calls[0]] == [103, 104, 105]


def test_reused_camera_buffer_does_not_corrupt_samples():
    buf = make_frame(100)

    class Reuse:
        n = 0
        open_calls = 0

        def open(self):
            pass

        def read(self):
            buf[:] = 100 + self.n
            self.n += 1
            return buf

        def close(self):
            pass

    live = FakeLiveness([0.99])
    m, _, _ = blive(live, cfg=live_cfg(frames=3))
    m.camera = Reuse()
    assert run(m).outcome is Outcome.MATCH
    assert [int(f[0, 0, 0]) for f, _ in live.calls[0]] == [100, 101, 102]


def test_cancel_during_scoring_is_not_match():
    cancel = threading.Event()
    m, _, _ = blive(FakeLiveness([0.99], on_score=cancel.set))
    assert run(m, cancel=cancel).outcome is Outcome.CANCELLED


def test_deadline_passing_during_scoring_is_not_match():
    m, _, _ = blive(FakeLiveness([0.99]))
    m.liveness.on_score = lambda: m.clock.sleep(1000)
    r = run(m, deadline=50.0)
    assert r.outcome is Outcome.TIMEOUT


def test_liveness_diagnostic_is_emitted():
    events = []
    m, _, _ = blive(FakeLiveness([0.4, 0.99]))
    m.on_frame = events.append
    assert run(m).outcome is Outcome.MATCH
    checks = [e for e in events if e.get("gate") == "liveness"]
    assert [e["liveness"] for e in checks] == [0.4, 0.99]


def test_score_equal_to_threshold_passes_and_just_below_fails():
    m, _, _ = blive(FakeLiveness([0.95]), cfg=live_cfg(threshold=0.95))
    assert run(m).outcome is Outcome.MATCH
    m, _, _ = blive(FakeLiveness([0.9499]), cfg=live_cfg(threshold=0.95))
    assert run(m).outcome is Outcome.NO_MATCH


@pytest.mark.parametrize(
    "value", [None, [0.9, 0.9], np.array([0.9, 0.9]), np.float32("nan"), np.array(np.nan), object()]
)
def test_odd_checker_return_values_never_match(value):
    m, _, _ = blive(FakeLiveness([value]))
    assert run(m).outcome is Outcome.ERROR


@pytest.mark.parametrize("value", [np.float32(0.99), np.float64(0.99), np.array(0.99)])
def test_numpy_scalar_scores_are_accepted(value):
    m, _, _ = blive(FakeLiveness([value]))
    assert run(m).outcome is Outcome.MATCH


def test_single_frame_liveness_uses_one_sample():
    live = FakeLiveness([0.99])
    m, _, _ = blive(live, cfg=FaceCfg(consecutive_matches=1, liveness=LivenessCfg(frames=1)))
    assert run(m).outcome is Outcome.MATCH and len(live.calls[0]) == 1


@pytest.mark.parametrize("frames", [[make_frame(0)], [None]])
def test_dark_or_missing_frames_never_reach_the_checker(frames):
    live = FakeLiveness([0.99])
    m, _, _ = blive(live, frames=frames, tick=0.5)
    assert run(m, deadline=20.0).outcome is Outcome.TIMEOUT and not live.calls


def test_base_exception_from_checker_is_not_a_match():
    def interrupt():
        raise KeyboardInterrupt

    m, cam, _ = blive(FakeLiveness([0.99], on_score=interrupt))
    with pytest.raises(KeyboardInterrupt):
        run(m)
    assert cam.close_calls == 1  # camera still released


def test_checker_mutating_its_samples_cannot_pass_a_failed_check():
    def wipe(live=None):
        for call in live.calls:
            call.clear()

    live = FakeLiveness([0.1])
    live.on_score = lambda: wipe(live)
    m, _, _ = blive(live)
    assert run(m).outcome is Outcome.NO_MATCH


def test_on_view_is_called_once_per_frame_with_faces_and_numbers():
    frames = [None, make_frame(5), make_frame(128), make_frame(128), make_frame(128)]
    faces = [[], [make_box()]]
    live = FakeLiveness([0.99])
    cfg = FaceCfg(liveness=LivenessCfg(frames=2))
    m, _, _ = build([GOOD], frames=frames, faces=faces, cfg=cfg, liveness=live)
    seen = []
    m.on_view = lambda frame, boxes, info: seen.append((len(boxes), info))
    assert run(m).outcome is Outcome.MATCH
    assert [(n, i["gate"]) for n, i in seen] == [(0, "dark"), (0, "noface"), (1, None), (1, "liveness")]
    assert seen[-1][1]["score"] > 0.99 and seen[-1][1]["liveness"] == 0.99


def test_on_view_errors_are_ignored():
    m, _, _ = build([GOOD])

    def boom(*args):
        raise RuntimeError

    m.on_view = boom
    assert run(m).outcome is Outcome.MATCH
