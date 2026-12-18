"""SFace embedder via cv2.FaceRecognizerSF."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from bioauth.core.errors import ConfigError
from bioauth.core.types import Embedding, FaceBox, Frame


class SFaceEmbedder:
    model_id = "sface-2021dec"

    def __init__(self, model: str):
        if not os.path.isfile(model):
            raise ConfigError("SFace model file not found")
        self.model = model
        self._rec: Any = None

    def embed(self, frame: Frame, face: FaceBox) -> Embedding:
        import cv2

        if self._rec is None:
            self._rec = cv2.FaceRecognizerSF.create(self.model, "")
        # Rebuild YuNet's 15-float row: x, y, w, h, 5 landmarks (x, y), score.
        row = np.concatenate(
            [
                np.array([face.x, face.y, face.w, face.h], dtype=np.float32),
                np.asarray(face.landmarks, dtype=np.float32).reshape(-1),
                np.array([face.score], dtype=np.float32),
            ]
        ).reshape(1, 15)
        aligned = self._rec.alignCrop(frame, row)
        vec = np.asarray(self._rec.feature(aligned), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            raise ValueError("zero-norm embedding")
        return Embedding((vec / norm).astype(np.float32), self.model_id)
