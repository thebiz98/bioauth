import threading
import time
from datetime import datetime

import numpy as np
import pytest

from bioauth.core.errors import DeviceUnavailable
from bioauth.core.interfaces import opened
from bioauth.core.types import AuthRequest, FaceTemplateSet, Outcome
from tests.fakes import (
    FakeCamera,
    FakeDetector,
    FakeEmbedder,
    FakeModality,
    MemoryStore,
    make_box,
    make_frame,
)


def test_camera_script_and_open_close():
    cam = FakeCamera([make_frame(), None])
    with opened(cam):
        assert cam.is_open
        assert cam.read() is not None
        assert cam.read() is None
        assert cam.read() is None
    assert (cam.open_calls, cam.close_calls, cam.is_open) == (1, 1, False)


def test_camera_fail_open_does_not_close():
    cam = FakeCamera(fail_open=True)
    with pytest.raises(DeviceUnavailable), opened(cam):
        pass
    assert cam.close_calls == 0


def test_detector_and_embedder():
    det = FakeDetector([[make_box()], []])
    assert len(det.detect(make_frame())) == 1
    assert det.detect(make_frame()) == []
    assert det.detect(make_frame()) == []
    emb = FakeEmbedder([[3.0, 4.0]], model_id="m")
    e = emb.embed(make_frame(), make_box())
    assert e.model_id == "m"
    assert np.isclose(np.linalg.norm(e.vector), 1.0)


def test_modality_results_and_calls():
    req = AuthRequest("u", "svc", time.monotonic() + 1)
    m = FakeModality(result=Outcome.NO_MATCH)
    assert m.authenticate(req, threading.Event()).outcome is Outcome.NO_MATCH
    assert m.calls == [req]


def test_modality_honours_cancel_and_deadline():
    m = FakeModality(delay=5)
    ev = threading.Event()
    ev.set()
    assert m.authenticate(AuthRequest("u", "s", time.monotonic() + 5), ev).outcome is Outcome.CANCELLED
    r = m.authenticate(AuthRequest("u", "s", time.monotonic() + 0.02), threading.Event())
    assert r.outcome is Outcome.TIMEOUT


def test_memory_store_roundtrip():
    s = MemoryStore()
    assert s.load("u") is None
    tpl = FaceTemplateSet("u", "m", [np.ones(2, dtype=np.float32)], datetime.now())
    s.save(tpl)
    assert s.load("u") is tpl
    s.delete("u")
    s.delete("u")
    assert s.load("u") is None
