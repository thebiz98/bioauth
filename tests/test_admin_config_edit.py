"""Editing the config file: checks, comments, hashes, symlinks and failures."""

from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path

import pytest

from bioauth.admin import config_edit
from bioauth.admin.config_edit import apply_changes, digest, load_checked
from bioauth.cli import pam_config
from bioauth.core.errors import BioauthError, ConfigError

EXAMPLE = Path(__file__).parents[1] / "config" / "config.example.toml"
UID = os.getuid()


@pytest.fixture
def cfg(tmp_path):
    d = tmp_path / "etc"
    d.mkdir(mode=0o755)
    p = d / "config.toml"
    p.write_bytes(EXAMPLE.read_bytes())
    p.chmod(0o644)
    return p


def apply(path, changes, sha=None, **kw):
    sha = sha or digest(path.read_bytes())
    return apply_changes(path, changes, sha, expected_uid=kw.pop("uid", UID), **kw)


def test_change_keeps_comments_and_writes_backup(cfg):
    old = cfg.read_bytes()
    sha = apply(cfg, {"face.match_threshold": 0.6, "general.log_level": "debug"})
    new = cfg.read_text()
    assert sha == digest(cfg.read_bytes())
    assert "match_threshold = 0.6         # cosine similarity" in new
    assert new.count("#") == old.decode().count("#")
    assert load_checked(cfg, UID).face.match_threshold == 0.6
    bak = cfg.with_name("config.toml.bak")
    assert bak.read_bytes() == old and bak.stat().st_mode & 0o777 == 0o644
    assert cfg.stat().st_mode & 0o777 == 0o644
    assert sorted(os.listdir(cfg.parent)) == ["config.toml", "config.toml.bak"]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[general]\ntimeout_seconds = 4\n",
        "[face]\nenabled = true # keep\n",
        "[face.camera]\ntype = 'opencv'\ndevices = ['/a']\n",
        "face = { enabled = true }\n",
        "[face]\nliveness = { enabled = true }\n",
    ],
)
def test_absent_sections_are_created(cfg, text):
    cfg.write_text(text)
    changes = {"face.liveness.threshold": 0.9, "face.match_threshold": 0.7}
    before = tomllib.loads(text)
    apply(cfg, changes)
    after = tomllib.loads(cfg.read_text())
    assert after["face"].pop("match_threshold") == 0.7
    assert after["face"]["liveness"].pop("threshold") == 0.9
    for table in (before, after):
        face = table.setdefault("face", {})
        if not face.get("liveness"):
            face.pop("liveness", None)
    assert after == before


def test_crlf_and_devices(cfg, tmp_path):
    by_id = tmp_path / "by-id"
    by_id.mkdir()
    (by_id / "cam-video-index0").touch()
    cfg.write_bytes(b"[face.camera]\r\ntype = 'opencv'\r\ndevices = ['/old'] # order\r\n")
    cam = str(by_id / "cam-video-index0")
    apply(cfg, {"face.camera.devices": [cam, "/old"]}, by_id_dir=by_id)
    data = cfg.read_bytes()
    assert b"# order\r\n" in data and data.count(b"\n") == data.count(b"\r\n")
    assert load_checked(cfg, UID).face.camera.options["devices"] == [cam, "/old"]


def test_new_camera_section_gets_a_type(cfg, tmp_path):
    (tmp_path / "cam").touch()
    cfg.write_text("")
    apply(cfg, {"face.camera.devices": [str(tmp_path / "cam")]}, by_id_dir=tmp_path)
    assert load_checked(cfg, UID).face.camera.type == "opencv"


@pytest.mark.parametrize("device", ["/dev/video0", "/etc/passwd", "http://example.invalid/stream"])
def test_unknown_device_refused(cfg, tmp_path, device):
    old = cfg.read_bytes()
    with pytest.raises(ConfigError, match="neither"):
        apply(cfg, {"face.camera.devices": [device]}, by_id_dir=tmp_path)
    assert cfg.read_bytes() == old


def test_devices_need_the_opencv_camera(cfg, tmp_path):
    cfg.write_text("[face.camera]\ntype = 'replay'\ndevices = ['/a']\n")
    with pytest.raises(ConfigError, match="opencv"):
        apply(cfg, {"face.camera.devices": ["/a"]}, by_id_dir=tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {},
        [],
        None,
        {"policy.allow_root": True},
        {"policy.services": {"sudo": "allow"}},
        {"face.store.root": "/tmp/x"},
        {"face.detector.model": "/tmp/x"},
        {"face.liveness.enabled": False},
        {"face.embedder.type": "os:system"},
        {"face.nonsense": 1},
        {"face": {}},
        {"face.match_threshold": 0.01},
        {"face.pitch_min": 0.8, "face.pitch_max": 0.2},
        {"general.no_face_abort_seconds": 30.0},
    ],
)
def test_refused_changes_leave_the_file(cfg, changes):
    old = cfg.read_bytes()
    with pytest.raises(ConfigError):
        apply(cfg, changes)
    assert cfg.read_bytes() == old and os.listdir(cfg.parent) == ["config.toml"]


def test_stale_hash(cfg):
    sha = digest(cfg.read_bytes())
    cfg.write_bytes(cfg.read_bytes() + b"# edited elsewhere\n")
    with pytest.raises(ConfigError, match="changed on disk"):
        apply(cfg, {"face.match_threshold": 0.6}, sha)


def test_symlinked_config_and_backup(cfg, tmp_path):
    victim = tmp_path / "victim"
    victim.write_text("keep")
    cfg.with_name("config.toml.bak").symlink_to(victim)
    apply(cfg, {"face.match_threshold": 0.6})
    assert victim.read_text() == "keep" and not cfg.with_name("config.toml.bak").is_symlink()
    real = tmp_path / "real.toml"
    real.write_bytes(cfg.read_bytes())
    cfg.unlink()
    cfg.symlink_to(real)
    old = real.read_bytes()
    with pytest.raises(ConfigError):
        apply(cfg, {"face.match_threshold": 0.7})
    assert real.read_bytes() == old and cfg.is_symlink()


def test_unsafe_places_refused(cfg):
    change = {"face.match_threshold": 0.6}
    with pytest.raises(ConfigError, match="owned by root"):
        apply(cfg, change, uid=UID + 1)
    cfg.chmod(0o666)
    with pytest.raises(ConfigError, match="writable"):
        apply(cfg, change)
    cfg.chmod(0o644)
    cfg.parent.chmod(0o777)
    with pytest.raises(ConfigError, match="writable"):
        apply(cfg, change)


def test_fifo_and_oversized_refused(cfg):
    cfg.write_bytes(b"#" * (config_edit.MAX_CONFIG_BYTES + 1))
    with pytest.raises(ConfigError, match="too large"):
        apply(cfg, {"face.match_threshold": 0.6})
    cfg.unlink()
    os.mkfifo(cfg)
    with pytest.raises(ConfigError, match="regular"):
        apply_changes(cfg, {"face.match_threshold": 0.6}, "x", expected_uid=UID)


@pytest.mark.parametrize("text", ["face = 3\n", "not toml [", "[face]\nliveness = 1\n"])
def test_odd_files_are_left_alone(cfg, text):
    cfg.write_text(text)
    with pytest.raises(ConfigError):
        apply(cfg, {"face.liveness.threshold": 0.9})
    assert cfg.read_text() == text


@pytest.mark.parametrize("failing", [1, 2])
def test_write_failure_leaves_the_file(cfg, monkeypatch, failing):
    old, real, calls = cfg.read_bytes(), os.replace, []

    def replace(src, dst):
        calls.append(dst)
        if len(calls) == failing:
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(pam_config.os, "replace", replace)
    with pytest.raises(ConfigError, match="cannot write"):
        apply(cfg, {"face.match_threshold": 0.6})
    assert cfg.read_bytes() == old
    assert not [n for n in os.listdir(cfg.parent) if n.endswith(".tmp")]


def test_edit_that_changes_more_is_refused(cfg, monkeypatch):
    old = cfg.read_bytes()
    monkeypatch.setattr(config_edit, "_edit", lambda text, expected, changes: "[policy]\nallow_root = true\n")
    with pytest.raises(ConfigError, match="safely"):
        apply(cfg, {"face.match_threshold": 0.6})
    assert cfg.read_bytes() == old


def test_missing_tomlkit(cfg, monkeypatch):
    monkeypatch.setitem(sys.modules, "tomlkit", None)
    with pytest.raises(BioauthError, match="tomlkit"):
        apply(cfg, {"face.match_threshold": 0.6})
