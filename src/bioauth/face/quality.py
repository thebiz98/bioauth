"""Cheap frame quality gates."""

from __future__ import annotations

import cv2
import numpy as np

from bioauth.core.types import FaceBox, Frame


def _gray(frame: Frame) -> np.ndarray:
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def mean_brightness(frame: Frame) -> float:
    return float(_gray(frame).mean())


def too_dark(frame: Frame, min_brightness: float) -> bool:
    return mean_brightness(frame) < min_brightness


def too_blurry(frame: Frame, box: FaceBox, min_var: float) -> bool:
    """True if the Laplacian variance of the (clipped) face crop is below `min_var`; empty crop -> True."""
    h, w = frame.shape[:2]
    x0, y0 = max(0, box.x), max(0, box.y)
    x1, y1 = min(w, box.x + box.w), min(h, box.y + box.h)
    if x1 <= x0 or y1 <= y0:
        return True
    crop = _gray(frame[y0:y1, x0:x1])
    return float(cv2.Laplacian(crop, cv2.CV_64F).var()) < min_var
