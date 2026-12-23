import copy
import os
import stat
from pathlib import Path

import pytest

from bioauth.core.config import Config, check_root_owned, load_config, parse_config
from bioauth.core.errors import ConfigError

EXAMPLE = Path(__file__).resolve().parent.parent / "config" / "config.example.toml"


def test_example_config_parses():
    cfg = load_config(EXAMPLE)
    assert cfg.general.timeout_seconds == 4.0
    assert cfg.policy.services == {"gdm-password": "lockscreen_only"}
    assert cfg.face.camera.type == "opencv"
    assert "type" not in cfg.face.camera.options
    assert cfg.face.camera.options["width"] == 640
    assert cfg.face.store.options == {"root": "/var/lib/bioauth"}
    assert cfg.fingerprint.enabled is False and cfg.fingerprint.component.type == "fprintd"


def test_defaults_match_example():
    ex = load_config(EXAMPLE)
    d = parse_config({})
    assert d.general == ex.general
    assert d.policy.mode == ex.policy.mode and d.policy.skip_remote == ex.policy.skip_remote
    assert d.face.match_threshold == ex.face.match_threshold
    assert d.face.detector == ex.face.detector
    assert isinstance(d, Config)


def test_require_locked():
    assert parse_config({}).policy.require_locked is True
    assert load_config(EXAMPLE).policy.require_locked is True
    assert parse_config({"policy": {"require_locked": False}}).policy.require_locked is False
    for bad in ("no", 0, 1):
        with pytest.raises(ConfigError):
            parse_config({"policy": {"require_locked": bad}})


def test_unknown_keys():
    for data in (
        {"bogus": {}},
        {"general": {"bogus": 1}},
        {"policy": {"bogus": 1}},
        {"face": {"bogus": 1}},
    ):
        with pytest.raises(ConfigError):
            parse_config(data)


@pytest.mark.parametrize(
    "data",
    [
        {"general": {"timeout_seconds": 0}},
        {"general": {"timeout_seconds": 31}},
        {"general": {"timeout_seconds": "4"}},
        {"general": {"timeout_seconds": 4, "no_face_abort_seconds": 0}},
        {"general": {"timeout_seconds": 4, "no_face_abort_seconds": 5}},
        {"general": {"log_level": "loud"}},
        {"face": {"match_threshold": 1.5}},
        {"face": {"match_threshold": -1.5}},
        {"face": {"match_threshold": 0}},
        {"face": {"match_threshold": -0.2}},
        {"face": {"consecutive_matches": 0}},
        {"face": {"consecutive_matches": 21}},
        {"face": {"consecutive_matches": 2.5}},
        {"face": {"min_brightness": -1}},
        {"face": {"min_brightness": 256}},
        {"face": {"enabled": "yes"}},
        {"face": {"camera": {"devices": []}}},
        {"policy": {"mode": "either"}},
        {"policy": {"services": {"sudo": "maybe"}}},
        {"policy": {"skip_remote": 1}},
    ],
)
def test_invalid_values(data):
    with pytest.raises(ConfigError):
        parse_config(copy.deepcopy(data))


def test_boundaries_ok():
    parse_config({"general": {"timeout_seconds": 30, "no_face_abort_seconds": 30}})
    parse_config({"face": {"consecutive_matches": 20, "min_brightness": 0, "match_threshold": 0.99}})


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.toml")


def test_invalid_toml(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("[general\n")
    with pytest.raises(ConfigError):
        load_config(p)


def _st(uid=0, mode=0o644):
    return os.stat_result((stat.S_IFREG | mode, 0, 0, 1, uid, 0, 0, 0, 0, 0))


def test_root_owned_ok():
    check_root_owned("c", _st())


@pytest.mark.parametrize("st", [_st(uid=1000), _st(mode=0o664), _st(mode=0o646), _st(uid=1000, mode=0o666)])
def test_root_owned_rejected(st):
    with pytest.raises(ConfigError):
        check_root_owned("c", st)


@pytest.mark.skipif(os.geteuid() == 0, reason="test file would be root owned")
def test_load_requires_root_owned(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("")
    with pytest.raises(ConfigError):
        load_config(p, require_root_owned=True)


def test_new_face_gate_defaults_and_overrides():
    f = parse_config({}).face
    assert (f.match_threshold, f.max_yaw, f.pitch_min, f.pitch_max, f.min_face_ratio) == (
        0.50,
        0.15,
        0.35,
        0.75,
        0.25,
    )
    f = parse_config({"face": {"max_yaw": 1, "pitch_min": 0.2, "pitch_max": 0.9, "min_face_ratio": 0.5}}).face
    assert (f.max_yaw, f.pitch_min, f.pitch_max, f.min_face_ratio) == (1.0, 0.2, 0.9, 0.5)


@pytest.mark.parametrize(
    "face",
    [
        {"max_yaw": 0},
        {"max_yaw": 1.5},
        {"max_yaw": "x"},
        {"pitch_min": 0},
        {"pitch_max": 1},
        {"pitch_min": 0.6, "pitch_max": 0.5},
        {"pitch_min": 0.5, "pitch_max": 0.5},
        {"min_face_ratio": 0},
        {"min_face_ratio": 1},
        {"min_face_ratio": True},
    ],
)
def test_bad_face_gate_values(face):
    with pytest.raises(ConfigError):
        parse_config({"face": face})


def test_liveness_defaults_on():
    lv = parse_config({}).face.liveness
    assert (lv.enabled, lv.threshold, lv.frames, lv.max_failures) == (True, 0.95, 5, 2)
    assert lv.component.type == "minifasnet"
    assert set(lv.component.options) == {"model_v1se", "model_v2"}
    assert parse_config({"face": {"liveness": {}}}).face.liveness == lv


def test_liveness_partial_sections():
    lv = parse_config({"face": {"liveness": {"enabled": False}}}).face.liveness
    assert lv.enabled is False and lv.component.type == "minifasnet"
    lv = parse_config({"face": {"liveness": {"threshold": 0.9, "frames": 3}}}).face.liveness
    assert (lv.threshold, lv.frames, lv.component.type) == (0.9, 3, "minifasnet")


def test_liveness_component_merging():
    lv = parse_config({"face": {"liveness": {"type": "minifasnet", "model_v2": "/x/v2.onnx"}}}).face.liveness
    assert lv.component.options["model_v2"] == "/x/v2.onnx"
    assert lv.component.options["model_v1se"].endswith("MiniFASNetV1SE.onnx")
    lv = parse_config({"face": {"liveness": {"type": "my.mod:Live", "a": 1, "threshold": 0.8}}}).face.liveness
    assert lv.component.type == "my.mod:Live" and lv.component.options == {"a": 1}
    assert lv.threshold == 0.8


@pytest.mark.parametrize(
    "liveness",
    [
        {"model_v2": "/x"},  # options without a type
        {"threshold": 0},
        {"threshold": 1},
        {"threshold": "high"},
        {"frames": 0},
        {"frames": 21},
        {"frames": 2.5},
        {"max_failures": 0},
        {"max_failures": 11},
        {"enabled": "yes"},
        "nope",
    ],
)
def test_liveness_invalid(liveness):
    with pytest.raises(ConfigError):
        parse_config({"face": {"liveness": liveness}})


def test_liveness_boundaries_ok():
    for lv in ({"frames": 1, "max_failures": 1, "threshold": 0.01}, {"frames": 20, "max_failures": 10}):
        parse_config({"face": {"liveness": lv}})
