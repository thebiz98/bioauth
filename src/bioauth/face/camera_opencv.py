"""OpenCV (V4L2) camera: tries an ordered device list, first that yields a frame wins."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from bioauth.core.errors import DeviceUnavailable
from bioauth.core.types import Frame


def to_bgr(frame: Any) -> Frame | None:
    """Normalise to HxWx3 uint8 BGR. Returns None for unusable input."""
    if frame is None:
        return None
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3 or arr.size == 0:
        return None
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.shape[2] != 3:
        return None
    return np.ascontiguousarray(arr)


def _default_factory(path: str) -> Any:
    import cv2

    return cv2.VideoCapture(path, cv2.CAP_V4L2)


class OpenCVCamera:
    def __init__(
        self,
        devices: list[str],
        width: int = 640,
        height: int = 480,
        warmup_frames: int = 5,
        open_timeout: float = 1.5,
        fourcc: str = "MJPG",
        *,
        capture_factory: Callable[[str], Any] | None = None,
    ):
        self.devices = list(devices)
        self.width = width
        self.height = height
        self.warmup_frames = warmup_frames
        self.open_timeout = open_timeout
        self.fourcc = fourcc
        self._factory = capture_factory or _default_factory
        self._cap: Any = None
        self.position: int | None = None  # 1-based place in `devices` of the open camera, for the log

    def _try(self, path: str) -> Any | None:
        import cv2

        cap = None
        try:
            cap = self._factory(path)
            if not cap.isOpened():
                cap.release()
                return None
            if len(self.fourcc) == 4:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            end = time.monotonic() + self.open_timeout
            while True:
                ok, frame = cap.read()
                if ok and to_bgr(frame) is not None:
                    return cap
                if time.monotonic() >= end:
                    break
                time.sleep(0.01)
        except Exception:  # noqa: S110 - unusable device: release below, try the next one
            pass
        if cap is not None:
            with contextlib.suppress(Exception):
                cap.release()
        return None

    def open(self) -> None:
        if self._cap is not None:
            return
        for position, path in enumerate(self.devices, 1):
            cap = self._try(path)
            if cap is not None:
                self._cap, self.position = cap, position
                break
        else:
            raise DeviceUnavailable(f"no camera could be opened ({len(self.devices)} tried)")
        for _ in range(self.warmup_frames):
            self._cap.read()

    def read(self) -> Frame | None:
        if self._cap is None:
            return None
        try:
            ok, frame = self._cap.read()
        except Exception:
            return None
        return to_bgr(frame) if ok else None

    def close(self) -> None:
        cap, self._cap = self._cap, None
        self.position = None
        if cap is not None:
            with contextlib.suppress(Exception):
                cap.release()
