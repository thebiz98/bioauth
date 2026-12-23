import numpy as np
import pytest

from bioauth.core.errors import DeviceUnavailable
from bioauth.face.camera_opencv import OpenCVCamera


class FakeCap:
    def __init__(self, opened=True, frames=None):
        self.opened = opened
        self.frames = list(frames or [])
        self.reads = 0
        self.released = 0
        self.props = {}

    def isOpened(self):
        return self.opened

    def set(self, k, v):
        self.props[k] = v
        return True

    def read(self):
        self.reads += 1
        if self.frames:
            return True, self.frames.pop(0)
        return False, None

    def release(self):
        self.released += 1


def color(v):
    return np.full((4, 6, 3), v, dtype=np.uint8)


def factory(caps):
    tried = []

    def f(path):
        tried.append(path)
        return caps[path]

    return f, tried


def test_first_fails_second_works():
    caps = {"a": FakeCap(opened=False), "b": FakeCap(frames=[color(1)] * 10)}
    f, tried = factory(caps)
    cam = OpenCVCamera(["a", "b"], warmup_frames=0, capture_factory=f)
    cam.open()
    assert tried == ["a", "b"] and cam.position == 2
    assert caps["a"].released == 1
    assert cam.read() is not None


def test_all_fail_raises_without_paths():
    caps = {"/dev/x": FakeCap(opened=False), "/dev/y": FakeCap(frames=[])}
    f, _ = factory(caps)
    cam = OpenCVCamera(["/dev/x", "/dev/y"], open_timeout=0.05, capture_factory=f)
    with pytest.raises(DeviceUnavailable) as e:
        cam.open()
    assert "/dev" not in str(e.value) and "2" in str(e.value)
    assert caps["/dev/y"].released == 1


def test_empty_devices():
    with pytest.raises(DeviceUnavailable):
        OpenCVCamera([], capture_factory=lambda p: FakeCap()).open()


def test_warmup_discarded():
    frames = [color(i) for i in range(20)]
    cap = FakeCap(frames=frames)
    cam = OpenCVCamera(["a"], warmup_frames=3, capture_factory=lambda p: cap)
    cam.open()
    # 1 frame consumed by the open probe, 3 by warmup -> next is frame index 4
    assert cam.read()[0, 0, 0] == 4


def test_gray_to_bgr():
    gray2d = np.full((4, 6), 7, dtype=np.uint8)
    gray3 = np.full((4, 6, 1), 9, dtype=np.uint8)
    cap = FakeCap(frames=[gray2d, gray2d, gray3])
    cam = OpenCVCamera(["a"], warmup_frames=0, capture_factory=lambda p: cap)
    cam.open()
    f = cam.read()
    assert f.shape == (4, 6, 3) and f.dtype == np.uint8 and f[0, 0, 2] == 7
    f = cam.read()
    assert f.shape == (4, 6, 3) and f[0, 0, 0] == 9


def test_close_idempotent_and_read_after_close():
    cap = FakeCap(frames=[color(1)] * 5)
    cam = OpenCVCamera(["a"], warmup_frames=0, capture_factory=lambda p: cap)
    cam.open()
    cam.close()
    cam.close()
    assert cap.released == 1 and cam.position is None
    assert cam.read() is None


def test_read_miss_returns_none():
    cap = FakeCap(frames=[color(1)])
    cam = OpenCVCamera(["a"], warmup_frames=0, capture_factory=lambda p: cap)
    cam.open()
    assert cam.read() is None
