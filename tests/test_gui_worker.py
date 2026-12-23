"""CameraWorker with a fake camera and models; the thread is real."""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from bioauth.core.config import ComponentCfg, Config, LivenessCfg  # noqa: E402
from bioauth.gui import worker as worker_mod  # noqa: E402
from bioauth.gui.worker import CameraWorker, Trial  # noqa: E402
from tests.fakes import (  # noqa: E402
    FakeCamera,
    FakeDetector,
    FakeEmbedder,
    FakeLiveness,
    make_box,
    make_noise_frame,
    pose_landmarks,
)

FRAME = make_noise_frame(480, 640)
BOX = make_box(170, 90, 300, 300)


def wait(qapp, done, seconds: float = 5.0) -> None:
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "timed out"
        qapp.processEvents()
        time.sleep(0.002)


class Clock:
    """Each call is `step` seconds later, so holds and timeouts pass quickly."""

    def __init__(self, step: float = 0.3) -> None:
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class Rig:
    def __init__(self, qapp, **parts) -> None:
        self.qapp = qapp
        self.parts = {
            "camera": FakeCamera([FRAME], repeat_last=True),
            "detector": FakeDetector([[BOX]], repeat_last=True),
            "embedder": FakeEmbedder([(1.0, 0.0)]),
            "liveness": FakeLiveness([0.99]),
            **parts,
        }
        self.worker = CameraWorker(build=self._build, clock=Clock(), interval=0.001)
        self.got: dict[str, list] = {}
        for name in ("view", "captured", "enroll_failed", "trial_done", "camera_error"):
            self._record(name)
        for name in ("task_error", "camera_released"):
            self._record(name)
        self.worker.view.connect(lambda *_: self.worker.view_done())

    def _record(self, name: str) -> None:
        self.got[name] = []
        getattr(self.worker, name).connect(lambda *a: self.got[name].append(a))

    def _build(self, kind, component):
        part = self.parts[kind]
        if isinstance(part, Exception):
            raise part
        return part

    def start(self, cfg: Config | None = None) -> None:
        self.worker.set_config(cfg or Config())
        self.worker.start_camera()

    def until(self, name: str, count: int = 1) -> list:
        wait(self.qapp, lambda: len(self.got[name]) >= count)
        return self.got[name]


@pytest.fixture
def rig(qapp):
    rigs = []

    def _rig(**parts) -> Rig:
        rigs.append(Rig(qapp, **parts))
        return rigs[-1]

    yield _rig
    for r in rigs:
        assert r.worker.stop()
        assert not getattr(r.parts["camera"], "is_open", False)


def test_preview_and_acknowledged_release(rig) -> None:
    r = rig()
    r.start()
    image, boxes, info, update = r.until("view", 3)[0]
    assert (image.width(), image.height()) == (640, 480) and boxes[0].score == 0.99 and update is None
    ticket = r.worker.stop_camera()
    assert r.until("camera_released")[0] == (ticket,)
    camera = r.parts["camera"]
    assert not camera.is_open and camera.close_calls == 1
    r.worker.start_camera()
    wait(r.qapp, lambda: camera.open_calls == 2)


def test_frames_are_dropped_until_the_view_is_shown(qapp) -> None:
    r = Rig(qapp)
    r.worker.view.disconnect()
    r._record("view")
    r.start()
    r.until("view")
    wait(qapp, lambda: r.parts["camera"].read_calls > 20)
    qapp.processEvents()
    assert len(r.got["view"]) == 1
    assert r.worker.stop()


def test_busy_camera(rig) -> None:
    r = rig(camera=FakeCamera(fail_open=True))
    r.start()
    assert "busy" in r.until("camera_error")[0][0]
    assert r.worker.stop_camera() == 1 and r.until("camera_released")


def test_camera_that_stops_delivering(rig) -> None:
    r = rig(camera=FakeCamera([FRAME]))
    r.start()
    r.until("camera_error")
    assert not r.parts["camera"].is_open


def test_model_file_missing(qapp) -> None:
    cfg = Config()
    detector = ComponentCfg("yunet", {"model": "/nonexistent/yunet.onnx"})
    cfg = dataclasses.replace(cfg, face=dataclasses.replace(cfg.face, detector=detector))
    w = CameraWorker()
    errors: list[str] = []
    w.camera_error.connect(errors.append)
    w.set_config(cfg)
    w.start_camera()
    wait(qapp, lambda: errors)
    assert "Model file missing: /nonexistent/yunet.onnx" in errors[0]
    assert w.stop()


def poses(n: int = 8) -> list:
    """A face for each enrollment step, several frames each."""
    looks = [(0, 0.5), (0.1, 0.5), (-0.1, 0.5), (0, 0.42), (0, 0.58), (0, 0.5), (0, 0.5), (0, 0.5)]
    sizes = [300, 300, 300, 300, 300, 360, 250, 300]
    out = []
    for (yaw, pitch), size in zip(looks[:n], sizes[:n], strict=True):
        landmarks = pose_landmarks(170, 90, size, size, yaw, pitch)
        out.append([make_box(170, 90, size, size, landmarks=landmarks)])
    return out


class PoseDetector:
    """Shows the pose the embedder's count asks for."""

    def __init__(self, embedder: FakeEmbedder) -> None:
        self.embedder, self.faces = embedder, poses()

    def detect(self, frame):
        return self.faces[self.embedder.calls % 8]


def different_vectors() -> list:
    out = []
    for i in range(8):
        v = np.zeros(16)
        v[0] = 1.0
        v[i + 1] = 0.6
        out.append(v)
    return out


def test_enrolls_to_vectors_even_across_a_pause(rig) -> None:
    embedder = FakeEmbedder(different_vectors())
    r = rig(embedder=embedder, detector=PoseDetector(embedder))
    r.start()
    r.worker.enroll()
    wait(r.qapp, lambda: embedder.calls >= 2)
    r.worker.stop_camera()
    r.until("camera_released")
    r.worker.start_camera()
    vectors, model_id = r.until("captured")[0]
    assert len(vectors) == 8 and model_id == "fake-model"
    updates = [a[3] for a in r.got["view"] if a[3] is not None]
    assert any(u.captured for u in updates) and updates[-1].done


def test_enrollment_times_out(rig, monkeypatch) -> None:
    monkeypatch.setattr(worker_mod, "ENROLL_TIMEOUT", 3.0)
    r = rig(detector=FakeDetector())
    r.start()
    r.worker.enroll()
    assert "too long" in r.until("enroll_failed")[0][0]


def test_embedder_that_cannot_be_built(rig) -> None:
    r = rig(embedder=RuntimeError("boom"))
    r.start()
    r.worker.enroll()
    assert "RuntimeError" in r.until("task_error")[0][0]
    r.until("view")  # preview carries on


@pytest.mark.parametrize(
    "vector,live,passed,warned",
    [
        ((1.0, 0.0), 0.99, True, False),
        ((0.0, 1.0), 0.99, False, False),
        ((1.0, 0.0), 0.2, True, True),
        ((1.0, 0.0), RuntimeError("x"), True, True),
        ((1.0, 0.0), float("nan"), True, True),
    ],
)
def test_trial(rig, vector, live, passed, warned) -> None:
    r = rig(embedder=FakeEmbedder([vector]), liveness=FakeLiveness([live]))
    r.start()
    r.worker.trial([np.array([1.0, 0.0], dtype=np.float32)], "fake-model")
    result = r.until("trial_done")[0][0]
    assert result.passed is passed and bool(result.warning) is warned


def test_trial_needs_consecutive_matches() -> None:
    cfg = Config()
    lv = dataclasses.replace(cfg.face.liveness, enabled=False)
    face = dataclasses.replace(cfg.face, liveness=lv, consecutive_matches=3)
    trial = Trial(
        [np.array([1.0, 0.0])], "m", dataclasses.replace(cfg, face=face), FakeEmbedder([(1, 0)]), None
    )
    assert trial.process(FRAME, [BOX]) is None and trial.process(FRAME, [BOX]) is None
    assert trial.process(FRAME, []) is None and trial.streak == 0
    assert trial.process(FRAME, [BOX]) is None and trial.process(FRAME, [BOX]) is None
    assert trial.process(FRAME, [BOX]).passed
    assert not Trial([np.array([1.0, 0.0])], "m", cfg, None, None).expired().passed


def test_preview_reads_liveness_over_the_frames_of_an_unlock(rig) -> None:
    r = rig(liveness=FakeLiveness([0.72]))
    r.start()
    wait(r.qapp, lambda: any(v[2].liveness is not None for v in r.got["view"]))
    info = r.got["view"][-1][2]
    assert (info.hint, info.liveness, info.needs) == ("", 0.72, 0.95)
    assert r.got["view"][0][2].liveness is None  # not before there are enough frames
    assert all(len(call) == 5 for call in r.parts["liveness"].calls)


def test_preview_reading_ends_when_the_face_is_lost(rig) -> None:
    r = rig(detector=FakeDetector([[BOX]] * 8 + [[]], repeat_last=True))
    r.start()
    views = r.until("view", 12)
    assert any(v[2].liveness == 0.99 for v in views)
    assert views[-1][2].liveness is None and views[-1][2].hint == "I can't see your face"


@pytest.mark.parametrize("bad", [RuntimeError("x"), float("nan"), 1.5])
def test_preview_goes_on_when_liveness_cannot_run(rig, bad) -> None:
    r = rig(liveness=FakeLiveness([bad]))
    r.start()
    views = r.until("view", 12)
    assert views[-1][2].hint == "the liveness check could not run" and views[-1][2].liveness is None
    assert len(r.parts["liveness"].calls) == 1 and not r.got["camera_error"]


def test_preview_without_liveness(rig) -> None:
    face = dataclasses.replace(Config().face, liveness=LivenessCfg(enabled=False))
    r = rig()
    r.start(dataclasses.replace(Config(), face=face))
    assert r.until("view", 10)[-1][2].liveness is None and r.parts["liveness"].calls == []
