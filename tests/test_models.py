from pathlib import Path

import numpy as np
import pytest

from bioauth.core.types import FaceBox
from bioauth.face.detector_yunet import YuNetDetector
from bioauth.face.embedder_sface import SFaceEmbedder

pytestmark = pytest.mark.models

MODELS = Path(__file__).resolve().parent.parent / "models"
YUNET = MODELS / "face_detection_yunet_2023mar.onnx"
SFACE = MODELS / "face_recognition_sface_2021dec.onnx"
FAS_V1SE = MODELS / "MiniFASNetV1SE.onnx"
FAS_V2 = MODELS / "MiniFASNetV2.onnx"


def test_yunet_blank_frame():
    if not YUNET.exists():
        pytest.skip("model missing")
    det = YuNetDetector(str(YUNET))
    assert det.detect(np.zeros((480, 640, 3), dtype=np.uint8)) == []
    assert det.detect(np.zeros((240, 320, 3), dtype=np.uint8)) == []  # size change


def test_sface_embedding():
    if not SFACE.exists():
        pytest.skip("model missing")
    emb = SFaceEmbedder(str(SFACE))
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    lm = np.array([[270, 200], [370, 200], [320, 250], [285, 300], [355, 300]], dtype=np.float32)
    e = emb.embed(img, FaceBox(240, 160, 160, 190, 0.9, lm))
    assert e.model_id == "sface-2021dec"
    assert e.vector.shape == (128,) and e.vector.dtype == np.float32
    assert abs(float(np.linalg.norm(e.vector)) - 1.0) < 1e-5


def test_minifasnet_scores_in_range():
    if not (FAS_V1SE.exists() and FAS_V2.exists()):
        pytest.skip("model missing")
    from bioauth.face.liveness_minifasnet import MiniFASNetLiveness

    live = MiniFASNetLiveness(str(FAS_V1SE), str(FAS_V2))
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    lm = np.array([[270, 200], [370, 200], [320, 250], [285, 300], [355, 300]], dtype=np.float32)
    score = live.score([(img, FaceBox(240, 160, 160, 190, 0.9, lm))] * 2)
    assert 0.0 <= score <= 1.0


def test_missing_model_is_config_error(tmp_path):
    from bioauth.core.errors import ConfigError

    with pytest.raises(ConfigError):
        YuNetDetector(str(tmp_path / "no.onnx"))
    with pytest.raises(ConfigError):
        SFaceEmbedder(str(tmp_path / "no.onnx"))
    from bioauth.face.liveness_minifasnet import MiniFASNetLiveness

    with pytest.raises(ConfigError):
        MiniFASNetLiveness(str(tmp_path / "a.onnx"), str(tmp_path / "b.onnx"))
