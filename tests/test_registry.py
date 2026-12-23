import pytest

from bioauth.core import registry
from bioauth.core.config import ComponentCfg, parse_config
from bioauth.core.errors import ConfigError


def test_resolve_module_class():
    import collections

    assert registry.resolve("camera", "collections:OrderedDict") is collections.OrderedDict


def test_resolve_builtin_uses_dotted_target(monkeypatch):
    seen = []
    monkeypatch.setattr(registry, "_import", lambda t: seen.append(t) or object)
    registry.resolve("detector", "yunet")
    assert seen == ["bioauth.face.detector_yunet:YuNetDetector"]


def test_builtins_match_lld():
    assert registry.BUILTINS["store"] == {"file": "bioauth.storage.file_store:FileTemplateStore"}
    assert set(registry.BUILTINS) == {"camera", "detector", "embedder", "liveness", "store", "fingerprint"}


@pytest.mark.parametrize(
    ("kind", "name"),
    [
        ("nope", "x"),
        ("camera", "nope"),
        ("camera", "nomodule_xyz:Foo"),
        ("camera", "collections:Nope"),
        ("camera", ":"),
    ],
)
def test_resolve_errors(kind, name):
    with pytest.raises(ConfigError):
        registry.resolve(kind, name)


def test_build_passes_options():
    obj = registry.build("camera", ComponentCfg("collections:OrderedDict", {"a": 1}))
    assert dict(obj) == {"a": 1}


def test_build_bad_options():
    with pytest.raises(ConfigError):
        registry.build("camera", ComponentCfg("fractions:Fraction", {"bogus": 1}))


def test_build_modalities_none_enabled():
    cfg = parse_config({"face": {"enabled": False}, "fingerprint": {"enabled": False}})
    assert registry.build_modalities(cfg) == []


def test_build_modalities_fingerprint_only(monkeypatch):
    class Dummy:
        def __init__(self, **kw):
            self.kw = kw

    monkeypatch.setattr(registry, "resolve", lambda kind, t: Dummy)
    cfg = parse_config({"face": {"enabled": False}, "fingerprint": {"enabled": True}})
    mods = registry.build_modalities(cfg)
    assert len(mods) == 1 and isinstance(mods[0], Dummy)


def test_liveness_builtin_and_custom_type():
    assert registry.BUILTINS["liveness"] == {
        "minifasnet": "bioauth.face.liveness_minifasnet:MiniFASNetLiveness"
    }
    assert registry.resolve("liveness", "collections:OrderedDict").__name__ == "OrderedDict"


def _wire(monkeypatch, liveness_cfg):
    built = []

    class Dummy:
        def __init__(self, **kw):
            self.kw = kw

    def fake_build(kind, cfg):
        built.append(kind)
        return (kind, cfg.type)

    monkeypatch.setattr(registry, "build", fake_build)
    return built, registry.build_modalities(parse_config({"face": {"liveness": liveness_cfg}}))


def test_build_modalities_wires_liveness(monkeypatch):
    built, mods = _wire(monkeypatch, {})
    assert "liveness" in built and mods[0].liveness == ("liveness", "minifasnet")
    assert mods[0].face_cfg.liveness.enabled


def test_build_modalities_liveness_disabled(monkeypatch):
    built, mods = _wire(monkeypatch, {"enabled": False})
    assert "liveness" not in built and mods[0].liveness is None
