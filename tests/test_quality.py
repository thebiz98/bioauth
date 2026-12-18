import numpy as np

from bioauth.face.quality import mean_brightness, too_blurry, too_dark
from tests.fakes import make_box, make_frame, make_noise_frame


def test_brightness():
    assert mean_brightness(make_frame(100)) == 100
    assert too_dark(make_frame(10), 40)
    assert not too_dark(make_frame(100), 40)


def test_blur():
    box = make_box(5, 5, 30, 30)
    assert too_blurry(make_frame(128), box, 30.0)
    assert not too_blurry(make_noise_frame(), box, 30.0)


def test_box_clipped_and_empty():
    f = make_noise_frame()
    assert not too_blurry(f, make_box(-10, -10, 40, 40), 30.0)  # clipped, still has area
    assert too_blurry(f, make_box(500, 500, 20, 20), 30.0)  # fully outside
    assert too_blurry(f, make_box(10, 10, 0, 0), 30.0)


def test_gray_frame():
    g = np.full((20, 20), 90, dtype=np.uint8)
    assert mean_brightness(g) == 90
