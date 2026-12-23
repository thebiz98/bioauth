"""Field list, current values and value checks."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import fields as dc_fields
from pathlib import Path

import pytest

from bioauth.admin.fields import BY_KEY, FIELDS, TABS, check_value, current_values
from bioauth.core.config import Config, FaceCfg, GeneralCfg, PolicyCfg, parse_config

EDITABLE = {
    "general.timeout_seconds",
    "general.no_face_abort_seconds",
    "general.log_level",
    "face.match_threshold",
    "face.consecutive_matches",
    "face.min_brightness",
    "face.max_yaw",
    "face.pitch_min",
    "face.pitch_max",
    "face.min_face_ratio",
    "face.liveness.threshold",
    "face.liveness.frames",
    "face.liveness.max_failures",
    "face.camera.devices",
}


def test_editable_set_is_exactly_the_contract():
    assert {f.key for f in FIELDS if f.editable} == EDITABLE
    assert len(BY_KEY) == len(FIELDS)
    for f in FIELDS:
        assert f.tab in TABS and f.label and f.help
        assert f.editable != bool(f.reason)


def test_every_scalar_setting_has_a_field():
    for section, cls in (("general", GeneralCfg), ("policy", PolicyCfg), ("face", FaceCfg)):
        for f in dc_fields(cls):
            key = f"{section}.{f.name}"
            assert key in BY_KEY or any(k.startswith(key + ".") for k in BY_KEY), key


def test_current_values_are_complete_and_json_safe():
    cfg = parse_config({"policy": {"services": {"gdm-password": "lockscreen_only"}}})
    values = current_values(cfg)
    assert set(values) == set(BY_KEY)
    json.dumps(values, allow_nan=False)
    assert values["face.camera.devices"] == [] and values["face.camera.width"] == 640
    assert values["face.liveness.type"] == "minifasnet"
    assert values["face.liveness.model_v2"].endswith(".onnx")
    assert values["policy.services"] == {"gdm-password": "lockscreen_only"}


def test_defaults_pass_their_own_limits():
    values = current_values(Config())
    for f in FIELDS:
        if f.editable and f.kind != "devices":
            assert check_value(f, values[f.key]) == "", f.key


@pytest.mark.parametrize(
    "key,value",
    [
        ("face.match_threshold", 0.39),
        ("face.match_threshold", 0.96),
        ("face.match_threshold", math.nan),
        ("face.match_threshold", math.inf),
        ("face.match_threshold", True),
        ("face.match_threshold", "0.5"),
        ("face.match_threshold", None),
        ("face.match_threshold", 10**400),
        ("face.consecutive_matches", 1),
        ("face.consecutive_matches", 2.0),
        ("face.consecutive_matches", True),
        ("general.log_level", "trace"),
        ("general.log_level", ["info"]),
        ("face.camera.devices", []),
        ("face.camera.devices", "x"),
        ("face.camera.devices", [0]),
        ("face.camera.devices", ["a", "a"]),
        ("face.camera.devices", ["a\nb"]),
        ("face.camera.devices", [f"d{i}" for i in range(17)]),
        ("face.liveness.enabled", True),
        ("policy.allow_root", False),
        ("face.store.root", "/x"),
    ],
)
def test_check_value_rejects(key, value):
    assert check_value(BY_KEY[key], value)


def test_int_accepted_for_float():
    assert check_value(BY_KEY["face.min_brightness"], 40) == ""


def test_polkit_policy():
    path = Path(__file__).parents[1] / "data" / "polkit" / "org.bioauth.gui-helper.policy.in"
    action = ET.fromstring(path.read_bytes()).find("action")
    assert action.get("id") == "org.bioauth.gui-helper"
    assert action.findtext("message") == "Authentication is required to change face unlock settings"
    defaults = {e.tag: e.text for e in action.find("defaults")}
    assert defaults == {"allow_any": "no", "allow_inactive": "no", "allow_active": "auth_admin"}
    notes = {e.get("key"): e.text for e in action.findall("annotate")}
    assert notes == {
        "org.freedesktop.policykit.exec.path": "@BIOAUTH@",
        "org.freedesktop.policykit.exec.argv1": "gui-helper",
    }
