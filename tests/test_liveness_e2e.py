"""End to end: config -> registry -> FaceModality -> orchestrator -> pam_entry.main(), no camera or models.

Components are tiny classes in this module, loaded through `module:Class` like a user's own adapter.
"""

from datetime import UTC, datetime

import numpy as np
import pytest

from bioauth.cli import pam_entry
from bioauth.core import registry
from bioauth.core.config import parse_config
from bioauth.core.errors import ConfigError
from bioauth.core.types import FaceTemplateSet, Outcome
from bioauth.face.liveness_minifasnet import MiniFASNetLiveness
from tests.fakes import FakeEmbedder, FakeModality, make_box, make_frame
from tests.test_liveness_minifasnet import StubNet, real_logits

ME = "tests.test_liveness_e2e"
ENV = {"PAM_USER": "u", "PAM_SERVICE": "sudo", "PAM_TYPE": "auth"}


class Cam:
    def open(self):
        pass

    def read(self):
        return make_frame(128)

    def close(self):
        pass


class Det:
    def detect(self, frame):
        return [make_box()]


class Emb(FakeEmbedder):
    def __init__(self):
        super().__init__([(1.0, 0.0)])


class Store:
    def load(self, user):
        return FaceTemplateSet(
            user, "fake-model", [np.array([1.0, 0.0], dtype=np.float32)], datetime.now(UTC)
        )


class Spoof:
    def score(self, samples):
        return 0.01


class Live:
    def score(self, samples):
        return 0.99


class Broken:
    def score(self, samples):
        raise RuntimeError("boom")


class NoScore:
    pass


def cfg(liveness, mode="any", fingerprint=False):
    face = {
        "camera": {"type": f"{ME}:Cam"},
        "detector": {"type": f"{ME}:Det"},
        "embedder": {"type": f"{ME}:Emb"},
        "store": {"type": f"{ME}:Store"},
    }
    if liveness is not None:
        face["liveness"] = liveness
    return parse_config({"general": {"timeout_seconds": 5}, "policy": {"mode": mode}, "face": face})


def pam(config, build=registry.build_modalities):
    logs = []
    code = pam_entry.main(
        [],
        ENV,
        load=lambda *a, **k: config,
        check=lambda ctx, p: (True, "ok"),
        build=build,
        arm=lambda s: None,
        setup_log=lambda lvl: None,
        log=lambda *a: logs.append(a),
    )
    return code, logs


@pytest.mark.parametrize(
    ("liveness", "code"),
    [
        ({"type": f"{ME}:Live"}, 0),
        ({"type": f"{ME}:Spoof"}, 1),
        ({"type": f"{ME}:Broken"}, 1),
        ({"type": f"{ME}:NoScore"}, 1),
        ({"type": f"{ME}:Missing"}, 1),  # cannot import
        ({"type": "nonsense"}, 1),  # unknown builtin
        ({"type": f"{ME}:Live", "threshold": 0.995}, 1),  # stricter threshold than the checker gives
        ({"type": "minifasnet", "treshold": 0.5}, 1),  # typo with the builtin: bad options, never ignored
    ],
)
def test_pam_exit_code(liveness, code):
    assert pam(cfg(liveness))[0] == code


def test_pam_builtin_missing_model_file_exits_1(tmp_path):
    c = cfg(
        {"model_v1se": str(tmp_path / "a.onnx"), "model_v2": str(tmp_path / "b.onnx"), "type": "minifasnet"}
    )
    assert pam(c)[0] == 1


def test_pam_builtin_with_stub_nets(tmp_path, monkeypatch):
    for n in ("a", "b"):
        (tmp_path / f"{n}.onnx").write_bytes(b"x")
    c = cfg(
        {"type": "minifasnet", "model_v1se": str(tmp_path / "a.onnx"), "model_v2": str(tmp_path / "b.onnx")}
    )
    for p, want in ((0.999, 0), (0.5, 1), (0.001, 1)):
        nets = [StubNet(real_logits(p)), StubNet(real_logits(0.999))]
        monkeypatch.setattr(MiniFASNetLiveness, "_load", lambda self, nets=nets: nets)
        assert pam(c)[0] == want


def test_pam_corrupt_model_file_exits_1(tmp_path):
    """The real cv2 loader on garbage bytes must end in a password fallback, not a crash or a match."""
    for n in ("a", "b"):
        (tmp_path / f"{n}.onnx").write_bytes(b"not an onnx file")
    c = cfg(
        {"type": "minifasnet", "model_v1se": str(tmp_path / "a.onnx"), "model_v2": str(tmp_path / "b.onnx")}
    )
    code, logs = pam(c)
    assert code == 1 and logs and "allow" in logs[0]


def test_liveness_off_only_by_explicit_false():
    assert pam(cfg({"enabled": False}))[0] == 0  # explicit off: no checker needed
    assert cfg(None).face.liveness.enabled
    with pytest.raises(ConfigError):
        cfg({"enable": False})  # typo for the builtin: rejected, not silently ignored
    with pytest.raises(ConfigError):
        cfg({"enabled": 0})
    with pytest.raises(ConfigError):
        cfg({"enabled": "false"})


@pytest.mark.parametrize("value", [True, 1, "0.5", [0.5]])
def test_threshold_must_be_a_real_number(value):
    with pytest.raises(ConfigError):
        cfg({"threshold": value})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.5, 1.5])
def test_threshold_non_finite_or_out_of_range(value):
    with pytest.raises(ConfigError):
        parse_config({"face": {"liveness": {"threshold": value}}})


@pytest.mark.parametrize(("mode", "code"), [("any", 1), ("all", 1)])
def test_spoofed_face_never_matches_alone_or_with_failing_partner(mode, code):
    c = cfg({"type": f"{ME}:Spoof"}, mode=mode)
    face = registry.build_modalities(c)[0]
    other = FakeModality("fingerprint", result=Outcome.NO_MATCH)
    assert pam(c, build=lambda _: [face, other])[0] == code


def test_all_mode_requires_live_face_and_partner():
    c = cfg({"type": f"{ME}:Live"}, mode="all")
    face = registry.build_modalities(c)[0]
    assert pam(c, build=lambda _: [face, FakeModality("fp", result=Outcome.MATCH)])[0] == 0
    assert pam(c, build=lambda _: [face, FakeModality("fp", result=Outcome.NO_MATCH)])[0] == 1
    spoof = registry.build_modalities(cfg({"type": f"{ME}:Spoof"}, mode="all"))[0]
    assert pam(c, build=lambda _: [spoof, FakeModality("fp", result=Outcome.MATCH)])[0] == 1


def test_any_mode_other_modality_may_still_match():
    """By design, "any" lets a fingerprint match unlock even if the face was judged a spoof."""
    c = cfg({"type": f"{ME}:Spoof"}, mode="any")
    face = registry.build_modalities(c)[0]
    assert pam(c, build=lambda _: [face, FakeModality("fp", result=Outcome.MATCH)])[0] == 0
