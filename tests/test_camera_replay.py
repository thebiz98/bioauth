import cv2
import numpy as np
import pytest

from bioauth.core.errors import DeviceUnavailable
from bioauth.face.camera_replay import ReplaySource


def write_imgs(tmp_path, n=3, gray=False):
    for i in range(n):
        shape = (8, 10) if gray else (8, 10, 3)
        cv2.imwrite(str(tmp_path / f"{i:02d}.png"), np.full(shape, i * 10, dtype=np.uint8))
    (tmp_path / "notes.txt").write_text("x")


def test_exhaust_returns_none(tmp_path):
    write_imgs(tmp_path)
    s = ReplaySource(str(tmp_path))
    s.open()
    vals = [s.read()[0, 0, 0] for _ in range(3)]
    assert vals == [0, 10, 20]
    assert s.read() is None
    s.close()


def test_loop(tmp_path):
    write_imgs(tmp_path, 2)
    s = ReplaySource(str(tmp_path), loop=True)
    s.open()
    assert [s.read()[0, 0, 0] for _ in range(5)] == [0, 10, 0, 10, 0]


def test_gray_to_bgr(tmp_path):
    write_imgs(tmp_path, 1, gray=True)
    s = ReplaySource(str(tmp_path))
    s.open()
    assert s.read().shape == (8, 10, 3)


def test_empty_dir_and_missing(tmp_path):
    with pytest.raises(DeviceUnavailable):
        ReplaySource(str(tmp_path)).open()
    with pytest.raises(DeviceUnavailable):
        ReplaySource(str(tmp_path / "nope")).open()


def test_video_file(tmp_path):
    p = str(tmp_path / "v.avi")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 5, (16, 12))
    if not w.isOpened():
        pytest.skip("no video writer")
    for i in range(3):
        w.write(np.full((12, 16, 3), i * 50, dtype=np.uint8))
    w.release()
    s = ReplaySource(p)
    s.open()
    n = 0
    while s.read() is not None:
        n += 1
    assert n == 3
    s.close()
