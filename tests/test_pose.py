import math

import numpy as np

from bioauth.face.pose import estimate_pose, face_ratio, is_frontal
from tests.fakes import frontal_landmarks, make_box, make_frame

LIM = (0.15, 0.35, 0.75)


def lm(**over):
    pts = frontal_landmarks(0, 0, 100, 100).astype(np.float64)  # eyes (30,35)(70,35) nose (50,55)
    for k, v in over.items():
        pts[int(k[1])] = v
    return pts


def rotate(pts, deg):
    mid = (pts[0] + pts[1]) / 2
    a = math.radians(deg)
    r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (pts - mid) @ r.T + mid


def test_frontal():
    p = estimate_pose(lm())
    assert abs(p.yaw) < 1e-6 and abs(p.pitch - 0.5) < 1e-6 and abs(p.roll_deg) < 1e-6
    assert is_frontal(p, *LIM)


def test_turned_left_and_right_rejected():
    for dx in (-12, 12):
        pts = lm()
        pts[2, 0] += dx
        p = estimate_pose(pts)
        assert abs(p.yaw) == 12 / 40 and not is_frontal(p, *LIM)


def test_small_turn_within_limit():
    pts = lm()
    pts[2, 0] += 3  # yaw 0.075
    assert is_frontal(estimate_pose(pts), *LIM)


def test_up_down_rejected():
    for ny in (40, 70):  # pitch 0.125 / 0.875
        pts = lm()
        pts[2, 1] = ny
        assert not is_frontal(estimate_pose(pts), *LIM)


def test_rolled_frontal_passes():
    for deg in (-25, 15, 30):
        p = estimate_pose(rotate(lm(), deg))
        assert abs(p.roll_deg - deg) < 1e-6
        assert abs(p.yaw) < 1e-6 and abs(p.pitch - 0.5) < 1e-6
        assert is_frontal(p, *LIM)


def test_rolled_and_turned_rejected():
    pts = lm()
    pts[2, 0] += 12
    assert not is_frontal(estimate_pose(rotate(pts, 20)), *LIM)


def test_eye_order_swapped_gives_same_result():
    a = lm()
    a[2, 0] += 8
    b = a.copy()
    b[[0, 1]] = b[[1, 0]]
    b[[3, 4]] = b[[4, 3]]
    pa, pb = estimate_pose(a), estimate_pose(b)
    assert abs(abs(pa.yaw) - abs(pb.yaw)) < 1e-9 and abs(pa.pitch - pb.pitch) < 1e-9


def test_degenerate_returns_none_and_not_frontal():
    assert estimate_pose(np.zeros((5, 2))) is None
    pts = lm()
    pts[0] = pts[1]
    assert estimate_pose(pts) is None
    pts = lm()
    pts[3:, 1] = 20  # mouth above eyes
    assert estimate_pose(pts) is None
    assert estimate_pose(np.full((5, 2), np.nan)) is None
    assert estimate_pose(np.zeros((3, 2))) is None
    assert not is_frontal(None, *LIM)


def test_face_ratio():
    assert face_ratio(make_box(w=32), make_frame(w=64)) == 0.5
    assert face_ratio(make_box(w=32), make_frame(w=640)) == 0.05
