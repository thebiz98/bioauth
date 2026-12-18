"""Head pose and face size estimated from YuNet's 5 landmarks (pure numpy).

Landmark rows (image coordinates): right eye (appears on the image left), left eye, nose tip,
right mouth corner, left mouth corner. The maths only uses the eye midpoint, the eye distance and
the absolute yaw, so it does not depend on which eye comes first.

This is head pose, not eye gaze: looking sideways with the head straight is not detected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bioauth.core.types import FaceBox, Frame

_MIN_EYE_DIST = 1e-3
_MIN_MOUTH_DROP = 0.2  # mouth must sit at least this many eye-distances below the eye line


@dataclass(frozen=True)
class FacePose:
    yaw: float  # (nose_x - eye_mid_x) / eye_distance after de-rotation; ~0 when frontal
    pitch: float  # (nose_y - eye_y) / (mouth_y - eye_y); ~0.5 when frontal
    roll_deg: float  # angle of the eye line in degrees


def estimate_pose(landmarks: np.ndarray) -> FacePose | None:
    """Return the pose, or None for malformed or degenerate geometry (treated as not frontal)."""
    try:
        pts = np.asarray(landmarks, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if pts.shape != (5, 2) or not np.isfinite(pts).all():
        return None
    v = pts[1] - pts[0]
    if v[0] < 0:  # make the eye vector point left-to-right in the image, whatever the order
        v = -v
    eye_dist = float(np.hypot(v[0], v[1]))
    if eye_dist < _MIN_EYE_DIST:
        return None
    roll = math.atan2(float(v[1]), float(v[0]))
    mid = (pts[0] + pts[1]) / 2.0
    c, s = math.cos(-roll), math.sin(-roll)
    rot = np.array([[c, -s], [s, c]])
    p = (pts - mid) @ rot.T  # derotated about the eye midpoint; eye line now horizontal at y=0
    nose = p[2]
    mouth_y = float((p[3][1] + p[4][1]) / 2.0)
    if mouth_y < _MIN_MOUTH_DROP * eye_dist:
        return None
    yaw = float(nose[0]) / eye_dist
    pitch = float(nose[1]) / mouth_y
    if not (math.isfinite(yaw) and math.isfinite(pitch)):
        return None
    return FacePose(yaw, pitch, math.degrees(roll))


def is_frontal(pose: FacePose | None, max_yaw: float, pitch_min: float, pitch_max: float) -> bool:
    if pose is None:
        return False
    return abs(pose.yaw) <= max_yaw and pitch_min <= pose.pitch <= pitch_max


def face_ratio(box: FaceBox, frame: Frame) -> float:
    """Face box width over frame width (resolution independent)."""
    width = frame.shape[1]
    return float(box.w) / width if width > 0 else 0.0
