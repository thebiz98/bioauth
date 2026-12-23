"""MiniFASNet liveness: two small ONNX nets vote on whether the face is a real one.

The models come from the Minivision Silent-Face-Anti-Spoofing project (Apache-2.0); the ONNX export is
from yakhyo/face-anti-spoofing. Each net looks at a wide crop around the face (V1SE at 4.0x, V2 at 2.7x),
so it sees the surroundings (a phone bezel, a paper edge) and not just the face. The stricter of the two
decides per frame, and the frames are averaged.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from bioauth.core.errors import ConfigError
from bioauth.core.types import FaceBox, Frame

_SIZE = 80


def _softmax(v: np.ndarray) -> np.ndarray:
    e = np.exp(v - v.max())
    return e / e.sum()


class MiniFASNetLiveness:
    def __init__(self, model_v1se: str, model_v2: str):
        for path in (model_v1se, model_v2):
            if not os.path.isfile(path):
                raise ConfigError("MiniFASNet model file not found")
        # (model path, crop scale); nets are loaded on first use and can be replaced in tests.
        self._specs = ((model_v1se, 4.0), (model_v2, 2.7))
        self._nets: list[Any] | None = None

    def _load(self) -> list[Any]:
        if self._nets is None:
            import cv2

            self._nets = [cv2.dnn.readNet(path) for path, _ in self._specs]
        return self._nets

    def _real_prob(self, net: Any, scale: float, frame: Frame, face: FaceBox) -> float:
        import cv2

        if face.w <= 0 or face.h <= 0:
            raise ValueError("degenerate face box")
        sh, sw = frame.shape[:2]
        s = min((sh - 1) / face.h, (sw - 1) / face.w, scale)
        w, h = face.w * s, face.h * s
        x = min(max(face.x + face.w / 2 - w / 2, 0), sw - 1 - w)
        y = min(max(face.y + face.h / 2 - h / 2, 0), sh - 1 - h)
        x0, y0 = max(0, int(x)), max(0, int(y))
        crop = cv2.resize(frame[y0 : int(y + h) + 1, x0 : int(x + w) + 1], (_SIZE, _SIZE))
        net.setInput(crop.astype(np.float32).transpose(2, 0, 1)[None])  # BGR, 0-255, NCHW
        out = np.asarray(net.forward())
        if out.ndim != 2 or out.shape[0] != 1 or out.shape[1] < 2:
            raise ValueError("unexpected MiniFASNet output shape")
        if not np.isfinite(out).all():  # min() below would silently drop a NaN
            raise ValueError("MiniFASNet output is not finite")
        return float(_softmax(out[0].astype(np.float64))[1])  # class 1 = real

    def score(self, samples: Sequence[tuple[Frame, FaceBox]]) -> float:
        if not samples:
            raise ValueError("no samples")
        nets = self._load()
        per_frame = [
            min(
                self._real_prob(net, scale, frame, face)
                for net, (_, scale) in zip(nets, self._specs, strict=True)
            )
            for frame, face in samples
        ]
        return float(np.mean(per_frame))
