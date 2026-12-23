"""The settings the window shows, and the limits the window and the root helper enforce (LLD 13)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from bioauth.core.config import ComponentCfg, Config

TABS = ("General", "Policy", "Face", "Liveness", "Cameras")
MAX_DEVICES = 16
MAX_DEVICE_LENGTH = 4096


@dataclass(frozen=True)
class Field:
    """One setting. `kind`: float, int, bool, choice, str, devices or services."""

    key: str
    tab: str
    label: str
    help: str
    kind: str
    editable: bool = True
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    choices: tuple[str, ...] = ()
    unit: str = ""
    reason: str = ""  # why a locked setting is read-only


def _num(
    key: str, tab: str, label: str, help: str, kind: str, lo: float, hi: float, step: float, unit: str = ""
) -> Field:
    return Field(key, tab, label, help, kind, minimum=lo, maximum=hi, step=step, unit=unit)


def _locked(key: str, tab: str, label: str, help: str, kind: str, reason: str, unit: str = "") -> Field:
    return Field(key, tab, label, help, kind, editable=False, reason=reason, unit=unit)


_WHO = "Decides who can unlock and where, so it is changed only in the config file."
_WHAT = "Decides which code and model check your face, so it is changed only in the config file."
_DATA = "Decides where enrolled faces are read from, so it is changed only in the config file."
_SPOOF = "Turning this off would let a photo unlock, so it is changed only in the config file."
_HW = "Depends on the camera hardware; change it in the config file."

FIELDS: tuple[Field, ...] = (
    _num(
        "general.timeout_seconds",
        "General",
        "Time limit",
        "How long one unlock attempt may take before you are asked for your password.",
        "float",
        1.0,
        30.0,
        0.5,
        "s",
    ),
    _num(
        "general.no_face_abort_seconds",
        "General",
        "Give up if no face",
        "Stop early when no face is seen for this long. Cannot exceed the time limit.",
        "float",
        0.5,
        30.0,
        0.5,
        "s",
    ),
    Field(
        "general.log_level",
        "General",
        "Log detail",
        "How much is written to the system log.",
        "choice",
        choices=("debug", "info", "warning", "error"),
    ),
    _locked(
        "policy.services",
        "Policy",
        "Where face unlock is used",
        "The programs that may use it, and the rule for each.",
        "services",
        _WHO,
    ),
    _locked(
        "policy.mode",
        "Policy",
        "Combining methods",
        '"any": one successful method is enough. "all": every method must succeed.',
        "str",
        _WHO,
    ),
    _locked(
        "policy.require_locked",
        "Policy",
        "Require a locked screen",
        "Lock-screen rules only apply while your session is locked.",
        "bool",
        _WHO,
    ),
    _locked(
        "policy.skip_remote",
        "Policy",
        "Skip remote logins",
        "Never use the camera for logins over the network.",
        "bool",
        _WHO,
    ),
    _locked("policy.allow_root", "Policy", "Allow the root account", "Face unlock for root.", "bool", _WHO),
    _locked("face.enabled", "Face", "Face unlock", "Whether face unlock is used at all.", "bool", _WHO),
    _locked(
        "fingerprint.enabled", "Face", "Fingerprint unlock", "Whether fingerprints are used.", "bool", _WHO
    ),
    _locked("fingerprint.type", "Face", "Fingerprint backend", "Code that reads fingerprints.", "str", _WHAT),
    _num(
        "face.match_threshold",
        "Face",
        "Match strictness",
        "How similar a face must be to yours. Higher is stricter.",
        "float",
        0.40,
        0.95,
        0.01,
    ),
    _num(
        "face.consecutive_matches",
        "Face",
        "Matches in a row",
        "How many camera frames in a row must match.",
        "int",
        2,
        20,
        1,
        "frames",
    ),
    _num(
        "face.min_brightness",
        "Face",
        "Minimum brightness",
        "Darker frames are ignored.",
        "float",
        0,
        255,
        1,
    ),
    _num(
        "face.max_yaw",
        "Face",
        "Head turn limit",
        "How far your head may be turned. Smaller is stricter.",
        "float",
        0.05,
        0.40,
        0.01,
    ),
    _num(
        "face.pitch_min",
        "Face",
        "Chin up limit",
        "Lowest accepted nose position. Must be below the chin down limit.",
        "float",
        0.20,
        0.80,
        0.01,
    ),
    _num(
        "face.pitch_max",
        "Face",
        "Chin down limit",
        "Highest accepted nose position.",
        "float",
        0.20,
        0.80,
        0.01,
    ),
    _num(
        "face.min_face_ratio",
        "Face",
        "Minimum face size",
        "Face width as a share of the picture. Smaller faces are too far away.",
        "float",
        0.10,
        0.60,
        0.01,
    ),
    _locked("face.detector.type", "Face", "Face finder", "Code that finds faces.", "str", _WHAT),
    _locked("face.detector.model", "Face", "Face finder model", "Model file.", "str", _WHAT),
    _locked(
        "face.detector.min_score",
        "Face",
        "Face finder confidence",
        "How sure the finder must be that it sees a face.",
        "float",
        _WHAT,
    ),
    _locked("face.embedder.type", "Face", "Face recogniser", "Code that compares faces.", "str", _WHAT),
    _locked("face.embedder.model", "Face", "Face recogniser model", "Model file.", "str", _WHAT),
    _locked("face.store.type", "Face", "Face storage", "Code that stores enrolled faces.", "str", _DATA),
    _locked("face.store.root", "Face", "Face storage folder", "Folder with enrolled faces.", "str", _DATA),
    _locked(
        "face.liveness.enabled",
        "Liveness",
        "Photo and screen check",
        "Checks that the face is a live person.",
        "bool",
        _SPOOF,
    ),
    _num(
        "face.liveness.threshold",
        "Liveness",
        "Liveness strictness",
        "Higher rejects more fakes, and more real faces.",
        "float",
        0.50,
        0.99,
        0.01,
    ),
    _num(
        "face.liveness.frames",
        "Liveness",
        "Frames checked",
        "How many matching frames are checked for liveness.",
        "int",
        3,
        20,
        1,
        "frames",
    ),
    _num(
        "face.liveness.max_failures",
        "Liveness",
        "Failed checks allowed",
        "After this many failed checks you are asked for your password.",
        "int",
        1,
        5,
        1,
    ),
    _locked("face.liveness.type", "Liveness", "Liveness checker", "Code that runs the check.", "str", _WHAT),
    _locked("face.liveness.model_v1se", "Liveness", "Liveness model 1", "Model file.", "str", _WHAT),
    _locked("face.liveness.model_v2", "Liveness", "Liveness model 2", "Model file.", "str", _WHAT),
    Field(
        "face.camera.devices",
        "Cameras",
        "Camera order",
        "Cameras to try, first one that opens wins.",
        "devices",
    ),
    _locked("face.camera.type", "Cameras", "Camera backend", "Code that reads the camera.", "str", _WHAT),
    _locked("face.camera.width", "Cameras", "Picture width", "Requested width.", "int", _HW, "px"),
    _locked("face.camera.height", "Cameras", "Picture height", "Requested height.", "int", _HW, "px"),
    _locked(
        "face.camera.warmup_frames",
        "Cameras",
        "Warm-up frames",
        "Frames skipped while the camera adjusts.",
        "int",
        _HW,
    ),
    _locked(
        "face.camera.open_timeout",
        "Cameras",
        "Camera start limit",
        "How long to wait for a camera to deliver a picture.",
        "float",
        _HW,
        "s",
    ),
)

BY_KEY: dict[str, Field] = {f.key: f for f in FIELDS}

# Component options that a config may leave out.
_OPTION_DEFAULTS: dict[str, Any] = {
    "face.camera.devices": [],
    "face.camera.width": 640,
    "face.camera.height": 480,
    "face.camera.warmup_frames": 5,
    "face.camera.open_timeout": 1.5,
    "face.detector.min_score": 0.8,
    "face.store.root": "/var/lib/bioauth",
}


def _plain(v: Any) -> Any:
    """A JSON-safe copy of a config value."""
    if v is None or isinstance(v, bool | int | str):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    if isinstance(v, list | tuple):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    return str(v)


def current_values(cfg: Config) -> dict[str, Any]:
    """The value of every field in `cfg`, JSON-safe."""
    out: dict[str, Any] = {}
    for f in FIELDS:
        obj: Any = cfg
        *path, name = f.key.split(".")
        for part in path:
            obj = getattr(obj, part)
        if hasattr(obj, name):
            value = getattr(obj, name)
        else:
            component = obj if isinstance(obj, ComponentCfg) else obj.component
            if name == "type":
                value = component.type
            else:
                value = component.options.get(name, _OPTION_DEFAULTS.get(f.key))
        out[f.key] = _plain(value)
    return out


def check_value(field: Field, value: Any) -> str:
    """Empty if `value` is acceptable for `field`, else why not."""
    if not field.editable:
        return f"{field.label} can't be changed here"
    if field.kind in ("float", "int"):
        types = (int,) if field.kind == "int" else (int, float)
        if isinstance(value, bool) or not isinstance(value, types):
            return f"{field.label} must be a {'whole number' if field.kind == 'int' else 'number'}"
        # Comparisons first: they also work for integers too large to become a float. NaN fails them.
        if not field.minimum <= value <= field.maximum:
            return f"{field.label} must be between {field.minimum:g} and {field.maximum:g}"
        return ""
    if field.kind == "choice":
        if not isinstance(value, str) or value not in field.choices:
            return f"{field.label} must be one of: {', '.join(field.choices)}"
        return ""
    if field.kind == "devices":
        if not isinstance(value, list) or not value:
            return f"{field.label} needs at least one camera"
        if len(value) > MAX_DEVICES:
            return f"{field.label} can hold at most {MAX_DEVICES} cameras"
        if not all(isinstance(d, str) and 0 < len(d) <= MAX_DEVICE_LENGTH and d.isprintable() for d in value):
            return f"{field.label} must be a list of camera paths"
        if len(set(value)) != len(value):
            return f"{field.label} lists a camera twice"
        return ""
    return f"{field.label} can't be changed here"
