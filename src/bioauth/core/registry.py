"""Maps config `type` strings to classes. Imports are lazy so optional deps stay optional."""

from __future__ import annotations

import importlib
from typing import Any

from bioauth.core.config import ComponentCfg, Config
from bioauth.core.errors import ConfigError

BUILTINS: dict[str, dict[str, str]] = {
    "camera": {
        "opencv": "bioauth.face.camera_opencv:OpenCVCamera",
        "replay": "bioauth.face.camera_replay:ReplaySource",
    },
    "detector": {"yunet": "bioauth.face.detector_yunet:YuNetDetector"},
    "embedder": {"sface": "bioauth.face.embedder_sface:SFaceEmbedder"},
    "liveness": {"minifasnet": "bioauth.face.liveness_minifasnet:MiniFASNetLiveness"},
    "store": {"file": "bioauth.storage.file_store:FileTemplateStore"},
    "fingerprint": {"fprintd": "bioauth.fingerprint.fprintd:FprintdModality"},
}


def _import(target: str) -> type:
    module, _, cls = target.partition(":")
    if not module or not cls:
        raise ConfigError(f"bad class reference {target!r}, expected 'module:Class'")
    try:
        obj = getattr(importlib.import_module(module), cls)
    except (ImportError, AttributeError) as e:
        raise ConfigError(f"cannot import {target!r}: {e}") from e
    return obj


def resolve(kind: str, type_str: str) -> type:
    """Resolve a builtin short name or a 'module:Class' string to a class."""
    if kind not in BUILTINS:
        raise ConfigError(f"unknown component kind {kind!r}")
    if ":" in type_str:
        return _import(type_str)
    target = BUILTINS[kind].get(type_str)
    if target is None:
        raise ConfigError(f"unknown {kind} type {type_str!r}; builtins: {sorted(BUILTINS[kind])}")
    return _import(target)


def build(kind: str, cfg: ComponentCfg) -> Any:
    """Instantiate a component with its config options as keyword arguments."""
    cls = resolve(kind, cfg.type)
    try:
        return cls(**cfg.options)
    except TypeError as e:
        raise ConfigError(f"bad options for {kind} {cfg.type!r}: {e}") from e


def build_modalities(cfg: Config) -> list[Any]:
    """The only place that wires concrete classes together."""
    modalities: list[Any] = []
    if cfg.face.enabled:
        from bioauth.face.modality import FaceModality  # lazy: Phase 3 module

        modalities.append(
            FaceModality(
                camera=build("camera", cfg.face.camera),
                detector=build("detector", cfg.face.detector),
                embedder=build("embedder", cfg.face.embedder),
                store=build("store", cfg.face.store),
                liveness=build("liveness", cfg.face.liveness.component)
                if cfg.face.liveness.enabled
                else None,
                face_cfg=cfg.face,
                general_cfg=cfg.general,
            )
        )
    if cfg.fingerprint.enabled:
        modalities.append(build("fingerprint", cfg.fingerprint.component))
    return modalities
