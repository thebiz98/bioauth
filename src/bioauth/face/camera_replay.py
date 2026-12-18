"""Replay frames from an image directory or a video file (testing, offline evaluation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bioauth.core.errors import DeviceUnavailable
from bioauth.core.types import Frame
from bioauth.face.camera_opencv import to_bgr

_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


class ReplaySource:
    def __init__(self, path: str, loop: bool = False):
        self.path = path
        self.loop = loop
        self._files: list[Path] = []
        self._idx = 0
        self._cap: Any = None

    def open(self) -> None:
        import cv2

        p = Path(self.path)
        self._idx = 0
        self._files = []
        self._cap = None
        if p.is_dir():
            self._files = sorted(f for f in p.iterdir() if f.suffix.lower() in _IMAGE_EXT)
            if not self._files:
                raise DeviceUnavailable("replay: no images found")
        elif p.is_file():
            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                cap.release()
                raise DeviceUnavailable("replay: cannot open video")
            self._cap = cap
        else:
            raise DeviceUnavailable("replay: path not found")

    def read(self) -> Frame | None:
        import cv2

        if self._cap is not None:
            ok, frame = self._cap.read()
            if not ok and self.loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            return to_bgr(frame) if ok else None
        while self._files:
            if self._idx >= len(self._files):
                if not self.loop:
                    return None
                self._idx = 0
            f = self._files[self._idx]
            self._idx += 1
            img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            out = to_bgr(img)
            if out is not None:
                return out
            if not self.loop and self._idx >= len(self._files):
                return None
        return None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._files = []
