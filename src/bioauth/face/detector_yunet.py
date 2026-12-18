"""YuNet face detector via cv2.FaceDetectorYN."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from bioauth.core.errors import ConfigError
from bioauth.core.types import FaceBox, Frame


class YuNetDetector:
    def __init__(self, model: str, min_score: float = 0.8, nms_threshold: float = 0.3, top_k: int = 50):
        if not os.path.isfile(model):
            raise ConfigError("YuNet model file not found")
        self.model = model
        self.min_score = min_score
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self._det: Any = None
        self._size: tuple[int, int] | None = None

    def detect(self, frame: Frame) -> list[FaceBox]:
        import cv2

        h, w = frame.shape[:2]
        if self._det is None:
            self._det = cv2.FaceDetectorYN.create(
                self.model,
                "",
                (w, h),
                score_threshold=self.min_score,
                nms_threshold=self.nms_threshold,
                top_k=self.top_k,
            )
            self._size = (w, h)
        elif self._size != (w, h):
            self._det.setInputSize((w, h))
            self._size = (w, h)
        _, rows = self._det.detect(frame)
        if rows is None:
            return []
        out = []
        for r in rows:
            out.append(
                FaceBox(
                    int(r[0]),
                    int(r[1]),
                    int(r[2]),
                    int(r[3]),
                    float(r[14]),
                    np.asarray(r[4:14], dtype=np.float32).reshape(5, 2),
                )
            )
        return out
