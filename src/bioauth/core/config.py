"""TOML configuration -> frozen, validated dataclasses."""

from __future__ import annotations

import os
import stat
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bioauth.core.errors import ConfigError

DEFAULT_PATH = "/etc/bioauth/config.toml"

_RULES = {"allow", "lockscreen_only"}
_MODES = {"any", "all"}
_LOG_LEVELS = {"debug", "info", "warning", "error"}


@dataclass(frozen=True)
class ComponentCfg:
    """A pluggable component: `type` (builtin name or "module:Class") and constructor options."""

    type: str
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GeneralCfg:
    timeout_seconds: float = 4.0
    no_face_abort_seconds: float = 2.0
    log_level: str = "info"


@dataclass(frozen=True)
class PolicyCfg:
    mode: str = "any"
    skip_remote: bool = True
    allow_root: bool = False
    require_locked: bool = True
    services: dict[str, str] = field(default_factory=dict)


def _default_camera() -> ComponentCfg:
    return ComponentCfg("opencv", {"width": 640, "height": 480, "warmup_frames": 5, "open_timeout": 1.5})


def _default_detector() -> ComponentCfg:
    return ComponentCfg(
        "yunet", {"model": "/opt/bioauth/models/face_detection_yunet_2023mar.onnx", "min_score": 0.8}
    )


def _default_embedder() -> ComponentCfg:
    return ComponentCfg("sface", {"model": "/opt/bioauth/models/face_recognition_sface_2021dec.onnx"})


def _default_store() -> ComponentCfg:
    return ComponentCfg("file", {"root": "/var/lib/bioauth"})


def _default_liveness_component() -> ComponentCfg:
    return ComponentCfg(
        "minifasnet",
        {
            "model_v1se": "/opt/bioauth/models/MiniFASNetV1SE.onnx",
            "model_v2": "/opt/bioauth/models/MiniFASNetV2.onnx",
        },
    )


@dataclass(frozen=True)
class LivenessCfg:
    """Anti-spoofing: the frames that matched must also look like a live face."""

    enabled: bool = True
    threshold: float = 0.95
    frames: int = 5
    max_failures: int = 2
    component: ComponentCfg = field(default_factory=_default_liveness_component)


@dataclass(frozen=True)
class FaceCfg:
    enabled: bool = True
    match_threshold: float = 0.50
    consecutive_matches: int = 2
    min_brightness: float = 40
    max_yaw: float = 0.15
    pitch_min: float = 0.35
    pitch_max: float = 0.75
    min_face_ratio: float = 0.20
    camera: ComponentCfg = field(default_factory=_default_camera)
    detector: ComponentCfg = field(default_factory=_default_detector)
    embedder: ComponentCfg = field(default_factory=_default_embedder)
    store: ComponentCfg = field(default_factory=_default_store)
    liveness: LivenessCfg = field(default_factory=LivenessCfg)


@dataclass(frozen=True)
class FingerprintCfg:
    enabled: bool = False
    component: ComponentCfg = field(default_factory=lambda: ComponentCfg("fprintd"))


@dataclass(frozen=True)
class Config:
    general: GeneralCfg = field(default_factory=GeneralCfg)
    policy: PolicyCfg = field(default_factory=PolicyCfg)
    face: FaceCfg = field(default_factory=FaceCfg)
    fingerprint: FingerprintCfg = field(default_factory=FingerprintCfg)


# ---------------------------------------------------------------- helpers


def _table(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"[{where}] must be a table")
    return value


def _check_keys(section: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ConfigError(f"unknown key(s) in [{where}]: {', '.join(unknown)}")


def _num(section: dict[str, Any], key: str, default: float, where: str) -> float:
    v = section.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise ConfigError(f"{where}.{key} must be a number")
    return float(v)


def _int(section: dict[str, Any], key: str, default: int, where: str) -> int:
    v = section.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int):
        raise ConfigError(f"{where}.{key} must be an integer")
    return v


def _bool(section: dict[str, Any], key: str, default: bool, where: str) -> bool:
    v = section.get(key, default)
    if not isinstance(v, bool):
        raise ConfigError(f"{where}.{key} must be a boolean")
    return v


def _str(section: dict[str, Any], key: str, default: str, where: str) -> str:
    v = section.get(key, default)
    if not isinstance(v, str):
        raise ConfigError(f"{where}.{key} must be a string")
    return v


def _component(section: Any, where: str, default: ComponentCfg) -> ComponentCfg:
    if section is None:
        return default
    t = _table(section, where)
    typ = t.get("type")
    if not isinstance(typ, str) or not typ:
        raise ConfigError(f"[{where}] needs a string 'type'")
    return ComponentCfg(typ, {k: v for k, v in t.items() if k != "type"})


def _liveness(section: Any) -> LivenessCfg:
    if section is None:
        return LivenessCfg()
    t = _table(section, "face.liveness")
    own = {"enabled", "threshold", "frames", "max_failures"}
    rest = {k: v for k, v in t.items() if k not in own}
    default = _default_liveness_component()
    if not rest:
        component = default
    else:
        component = _component(rest, "face.liveness", default)
        if component.type == "minifasnet":
            component = ComponentCfg(component.type, {**default.options, **component.options})
    threshold = _num(t, "threshold", 0.95, "face.liveness")
    frames = _int(t, "frames", 5, "face.liveness")
    max_failures = _int(t, "max_failures", 2, "face.liveness")
    if not 0 < threshold < 1:
        raise ConfigError("face.liveness.threshold must be in (0, 1)")
    if not 1 <= frames <= 20:
        raise ConfigError("face.liveness.frames must be in [1, 20]")
    if not 1 <= max_failures <= 10:
        raise ConfigError("face.liveness.max_failures must be in [1, 10]")
    return LivenessCfg(_bool(t, "enabled", True, "face.liveness"), threshold, frames, max_failures, component)


# ---------------------------------------------------------------- parsing


def parse_config(data: dict[str, Any]) -> Config:
    """Validate a parsed TOML dict and return a Config. Raises ConfigError."""
    _check_keys(data, {"general", "policy", "face", "fingerprint"}, "top level")

    g = _table(data.get("general", {}), "general")
    _check_keys(g, {"timeout_seconds", "no_face_abort_seconds", "log_level"}, "general")
    timeout = _num(g, "timeout_seconds", 4.0, "general")
    abort = _num(g, "no_face_abort_seconds", 2.0, "general")
    level = _str(g, "log_level", "info", "general").lower()
    if not 0 < timeout <= 30:
        raise ConfigError("general.timeout_seconds must be in (0, 30]")
    if not 0 < abort <= timeout:
        raise ConfigError("general.no_face_abort_seconds must be in (0, timeout_seconds]")
    if level not in _LOG_LEVELS:
        raise ConfigError(f"general.log_level must be one of {sorted(_LOG_LEVELS)}")
    general = GeneralCfg(timeout, abort, level)

    p = _table(data.get("policy", {}), "policy")
    _check_keys(p, {"mode", "skip_remote", "allow_root", "require_locked", "services"}, "policy")
    mode = _str(p, "mode", "any", "policy")
    if mode not in _MODES:
        raise ConfigError("policy.mode must be 'any' or 'all'")
    services = _table(p.get("services", {}), "policy.services")
    for svc, rule in services.items():
        if rule not in _RULES:
            raise ConfigError(f"policy.services.{svc}: rule must be one of {sorted(_RULES)}")
    policy = PolicyCfg(
        mode=mode,
        skip_remote=_bool(p, "skip_remote", True, "policy"),
        allow_root=_bool(p, "allow_root", False, "policy"),
        require_locked=_bool(p, "require_locked", True, "policy"),
        services=dict(services),
    )

    f = _table(data.get("face", {}), "face")
    _check_keys(
        f,
        {
            "enabled",
            "match_threshold",
            "consecutive_matches",
            "min_brightness",
            "max_yaw",
            "pitch_min",
            "pitch_max",
            "min_face_ratio",
            "camera",
            "detector",
            "embedder",
            "store",
            "liveness",
        },
        "face",
    )
    threshold = _num(f, "match_threshold", 0.50, "face")
    streak = _int(f, "consecutive_matches", 2, "face")
    brightness = _num(f, "min_brightness", 40, "face")
    max_yaw = _num(f, "max_yaw", 0.15, "face")
    pitch_min = _num(f, "pitch_min", 0.35, "face")
    pitch_max = _num(f, "pitch_max", 0.75, "face")
    min_ratio = _num(f, "min_face_ratio", 0.20, "face")
    if not 0 < threshold < 1:
        # A threshold <= 0 would accept almost any face; refuse it.
        raise ConfigError("face.match_threshold must be in (0, 1)")
    if not 1 <= streak <= 20:
        raise ConfigError("face.consecutive_matches must be in [1, 20]")
    if not 0 <= brightness <= 255:
        raise ConfigError("face.min_brightness must be in [0, 255]")
    if not 0 < max_yaw <= 1:
        raise ConfigError("face.max_yaw must be in (0, 1]")
    if not 0 < pitch_min < 1:
        raise ConfigError("face.pitch_min must be in (0, 1)")
    if not 0 < pitch_max < 1:
        raise ConfigError("face.pitch_max must be in (0, 1)")
    if pitch_min >= pitch_max:
        raise ConfigError("face.pitch_min must be less than face.pitch_max")
    if not 0 < min_ratio < 1:
        raise ConfigError("face.min_face_ratio must be in (0, 1)")
    d = FaceCfg()
    face = FaceCfg(
        enabled=_bool(f, "enabled", True, "face"),
        match_threshold=threshold,
        consecutive_matches=streak,
        min_brightness=brightness,
        max_yaw=max_yaw,
        pitch_min=pitch_min,
        pitch_max=pitch_max,
        min_face_ratio=min_ratio,
        camera=_component(f.get("camera"), "face.camera", d.camera),
        detector=_component(f.get("detector"), "face.detector", d.detector),
        embedder=_component(f.get("embedder"), "face.embedder", d.embedder),
        store=_component(f.get("store"), "face.store", d.store),
        liveness=_liveness(f.get("liveness")),
    )

    fp = _table(data.get("fingerprint", {}), "fingerprint")
    fp_enabled = _bool(fp, "enabled", False, "fingerprint")
    rest = {k: v for k, v in fp.items() if k != "enabled"}
    fingerprint = FingerprintCfg(
        fp_enabled,
        _component(rest, "fingerprint", ComponentCfg("fprintd")) if rest else ComponentCfg("fprintd"),
    )

    return Config(general, policy, face, fingerprint)


def check_root_owned(path: str | Path, st: os.stat_result | None = None) -> None:
    """Raise ConfigError unless `path` is owned by uid 0 and not group/world-writable."""
    st = st if st is not None else os.stat(path)
    if st.st_uid != 0:
        raise ConfigError(f"{path} must be owned by root")
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise ConfigError(f"{path} must not be group- or world-writable")


def load_config(path: str | Path = DEFAULT_PATH, require_root_owned: bool = False) -> Config:
    """Read, (optionally) permission-check, parse and validate a config file."""
    p = Path(path)
    try:
        if require_root_owned:
            check_root_owned(p)
            check_root_owned(p.parent)  # a writable directory would let anyone swap the file
        with p.open("rb") as fh:
            data = tomllib.load(fh)
    except FileNotFoundError as e:
        raise ConfigError(f"config file not found: {p}") from e
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"invalid TOML in {p}: {e}") from e
    except OSError as e:
        raise ConfigError(f"cannot read {p}: {e}") from e
    return parse_config(data)
