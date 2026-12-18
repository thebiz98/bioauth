import threading
import time

from bioauth.core.orchestrator import GRACE_SECONDS, run
from bioauth.core.types import AuthRequest, AuthResult, Outcome
from tests.fakes import FakeModality


def req(t: float = 2.0) -> AuthRequest:
    return AuthRequest("u", "sudo", time.monotonic() + t)


class Raising(FakeModality):
    def authenticate(self, req, cancel):
        raise RuntimeError("boom")


class BadAvail(FakeModality):
    def is_available(self):
        raise RuntimeError("boom")


class Deaf(FakeModality):
    """Ignores cancel and the deadline."""

    def authenticate(self, req, cancel):
        time.sleep(1.5)
        return AuthResult(self.name, Outcome.MATCH, 1.0)


class Spy(FakeModality):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.cancel = None
        self.started = threading.Event()

    def authenticate(self, req, cancel):
        self.cancel = cancel
        self.started.set()
        return super().authenticate(req, cancel)


def test_any_fast_match_beats_slow():
    t0 = time.monotonic()
    r = run([FakeModality("slow", delay=1.0), FakeModality("fast")], req(), "any")
    assert r.outcome is Outcome.MATCH and r.modality == "fast"
    assert time.monotonic() - t0 < 0.5


def test_any_no_match():
    r = run(
        [FakeModality("a", result=Outcome.NO_MATCH), FakeModality("b", result=Outcome.NO_MATCH)], req(), "any"
    )
    assert r.outcome is Outcome.NO_MATCH


def test_any_mixed_nomatch_unavailable_is_no_match():
    r = run(
        [FakeModality("a", result=Outcome.NO_MATCH), FakeModality("b", result=Outcome.UNAVAILABLE)],
        req(),
        "any",
    )
    assert r.outcome is Outcome.NO_MATCH


def test_any_all_unavailable():
    r = run([FakeModality("a", result=Outcome.UNAVAILABLE)], req(), "any")
    assert r.outcome is Outcome.UNAVAILABLE


def test_all_success_min_score():
    a = FakeModality("a", result=AuthResult("a", Outcome.MATCH, 0.9))
    b = FakeModality("b", result=AuthResult("b", Outcome.MATCH, 0.6))
    r = run([a, b], req(), "all")
    assert r.outcome is Outcome.MATCH and r.score == 0.6


def test_all_one_failure():
    r = run([FakeModality("a"), FakeModality("b", result=Outcome.NO_MATCH)], req(), "all")
    assert r.outcome is Outcome.NO_MATCH


def test_filtering():
    r = run([FakeModality("a", available=False), FakeModality("b", enrolled=False)], req(), "any")
    assert r.outcome is Outcome.UNAVAILABLE and r.modality == "orchestrator"
    m = FakeModality("c", available=False)
    r = run([m, FakeModality("d")], req(), "any")
    assert r.modality == "d" and not m.calls


def test_is_available_raising_skipped():
    r = run([BadAvail("bad"), FakeModality("ok")], req(), "any")
    assert r.modality == "ok" and r.outcome is Outcome.MATCH
    assert run([BadAvail("bad")], req(), "any").outcome is Outcome.UNAVAILABLE


def test_authenticate_raising_never_match():
    for mode in ("any", "all"):
        r = run([Raising("x")], req(), mode)
        assert r.outcome is not Outcome.MATCH
    assert run([Raising("x")], req(), "all").outcome is Outcome.ERROR


def test_timeout_with_deaf_modality():
    t0 = time.monotonic()
    r = run([Deaf("deaf")], req(0.2), "any")
    elapsed = time.monotonic() - t0
    assert r.outcome is Outcome.TIMEOUT and r.modality == "orchestrator"
    assert elapsed < 0.2 + GRACE_SECONDS + 0.3  # deadline + grace + slack, not the 1.5 s the modality takes


def test_cancel_set_after_win():
    spy = Spy("slow", delay=1.0)

    class Fast(FakeModality):
        def authenticate(self, req, cancel):
            assert spy.started.wait(1)
            return super().authenticate(req, cancel)

    r = run([Fast("fast"), spy], req(), "any")
    assert r.outcome is Outcome.MATCH
    time.sleep(0.05)
    assert spy.cancel is not None and spy.cancel.is_set()


def test_unknown_mode():
    assert run([FakeModality()], req(), "weird").outcome is Outcome.ERROR


class LateTimeout(FakeModality):
    """Notices the deadline late (after it, within the grace) and returns its own TIMEOUT."""

    def authenticate(self, req, cancel):
        time.sleep(max(0.0, req.deadline - time.monotonic()) + 0.2)
        return AuthResult(self.name, Outcome.TIMEOUT, 0.42, "frames=9 best=0.42")


def test_grace_lets_modality_timeout_through():
    r = run([LateTimeout("face")], req(0.2), "any")
    assert r.modality == "face" and r.outcome is Outcome.TIMEOUT
    assert r.score == 0.42 and r.detail == "frames=9 best=0.42"


def test_single_result_passes_through_with_detail():
    own = AuthResult("face", Outcome.NO_MATCH, 0.31, "frames=3 best=0.31")
    assert run([FakeModality("face", result=own)], req(), "any") == own


def test_two_no_match_still_orchestrator_no_match():
    a = AuthResult("a", Outcome.NO_MATCH, 0.3, "x")
    r = run([FakeModality("a", result=a), FakeModality("b", result=Outcome.NO_MATCH)], req(), "any")
    assert r.modality == "orchestrator" and r.outcome is Outcome.NO_MATCH


def test_deaf_modality_bounded_by_deadline_plus_grace():
    t0 = time.monotonic()
    r = run([Deaf("deaf"), FakeModality("b", result=Outcome.NO_MATCH)], req(0.1), "any")
    assert time.monotonic() - t0 < 0.1 + GRACE_SECONDS + 0.3
    assert r.outcome is Outcome.TIMEOUT
