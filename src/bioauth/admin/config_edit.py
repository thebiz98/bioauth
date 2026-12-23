"""Apply a few checked changes to the root-owned config file, keeping its comments (LLD 13)."""

from __future__ import annotations

import contextlib
import copy
import fcntl
import hashlib
import os
import stat
import tomllib
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from bioauth.admin.fields import BY_KEY, check_value
from bioauth.cli import pam_config
from bioauth.cli.doctor import BY_ID_DIR
from bioauth.core.config import DEFAULT_PATH, Config, parse_config
from bioauth.core.errors import BioauthError, ConfigError

MAX_CONFIG_BYTES = 256 * 1024
BACKUP_SUFFIX = ".bak"


def digest(data: bytes) -> str:
    """The hash that identifies one version of the config file."""
    return hashlib.sha256(data).hexdigest()


def _check_owner(path: Path, st: os.stat_result, uid: int) -> None:
    if st.st_uid != uid:
        raise ConfigError(f"{path} must be owned by root")
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise ConfigError(f"{path} must not be group- or world-writable")


def read_config_bytes(path: str | Path, expected_uid: int = 0) -> tuple[bytes, os.stat_result]:
    """The bytes of a regular, safely owned config file in a safely owned directory; no symlinks."""
    p = Path(path)
    try:
        parent = os.lstat(p.parent)
        if not stat.S_ISDIR(parent.st_mode):
            raise ConfigError(f"{p.parent} is not a directory")
        _check_owner(p.parent, parent, expected_uid)
        # O_NONBLOCK so that a FIFO in its place cannot block the open.
        fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise ConfigError(f"{p} is not a regular file")
            _check_owner(p, st, expected_uid)
            data = fh.read(MAX_CONFIG_BYTES + 1)
    except FileNotFoundError as e:
        raise ConfigError(f"config file not found: {p}") from e
    except OSError as e:
        raise ConfigError(f"cannot read {p}: {type(e).__name__}") from e
    if len(data) > MAX_CONFIG_BYTES:
        raise ConfigError(f"{p} is too large")
    return data, st


def _toml_dict(data: bytes) -> dict[str, Any]:
    try:
        return tomllib.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as e:
        raise ConfigError("the config file is not valid TOML") from e


def load_checked(path: str | Path, expected_uid: int = 0) -> Config:
    """Read, permission-check, parse and validate the config."""
    return parse_config(_toml_dict(read_config_bytes(path, expected_uid)[0]))


def _check_changes(changes: object) -> dict[str, Any]:
    if not isinstance(changes, dict) or not changes:
        raise ConfigError("no changes given")
    for key, value in changes.items():
        field = BY_KEY.get(key)
        if field is None:
            raise ConfigError("unknown setting")
        problem = check_value(field, value)
        if problem:
            raise ConfigError(problem)
    return changes


def _check_devices(devices: list[str], before: dict[str, Any], by_id_dir: str | Path) -> None:
    camera = before.get("face", {}).get("camera", {})
    if camera.get("type", "opencv") != "opencv":
        raise ConfigError("camera order can only be changed for the opencv camera")
    known = camera.get("devices")
    allowed = {d for d in known if isinstance(d, str)} if isinstance(known, list) else set()
    with contextlib.suppress(OSError):
        allowed |= {os.path.join(by_id_dir, n) for n in os.listdir(by_id_dir)}
    if any(d not in allowed for d in devices):
        raise ConfigError("a camera is neither in the config already nor connected")


def _expected(before: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """The parsed file as it must look after the edit."""
    out = copy.deepcopy(before)
    for key, value in changes.items():
        *path, name = key.split(".")
        table = out
        for part in path:
            table = table.setdefault(part, {})
        table[name] = value
    if "face.camera.devices" in changes:
        out["face"]["camera"].setdefault("type", "opencv")  # a new section is invalid without it
    return out


def _edit(text: str, expected: dict[str, Any], changes: dict[str, Any]) -> str:
    try:
        import tomlkit
        from tomlkit.items import InlineTable
    except ImportError as e:
        raise BioauthError("tomlkit is not installed; install bioauth with the [gui] extra") from e
    try:
        doc = tomlkit.parse(text)
        for key in changes:
            *path, name = key.split(".")
            table: Any = doc
            want: Any = expected
            for part in path:
                want = want[part]
                if part not in table:
                    inline = isinstance(table, InlineTable)
                    table[part] = tomlkit.inline_table() if inline else tomlkit.table()
                table = table[part]
            table[name] = want[name]
            if key == "face.camera.devices" and "type" not in table:
                table["type"] = want["type"]
        return tomlkit.dumps(doc)
    except Exception as e:
        raise ConfigError(f"cannot edit this config file ({type(e).__name__}); edit it by hand") from e


@contextlib.contextmanager
def _locked(directory: Path) -> Iterator[None]:
    """One writer at a time: concurrent edits would share the temporary file."""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise ConfigError("another change to the config is in progress") from e
        yield
    finally:
        os.close(fd)


def _write(path: Path, data: bytes, st: os.stat_result) -> None:
    """Atomic 0644 replace keeping the owner. A symlink at `path` is replaced, never followed."""
    target = SimpleNamespace(st_mode=0o644, st_uid=st.st_uid, st_gid=st.st_gid)
    pam_config.atomic_write(path, data.decode("utf-8"), target, pam_config._chown_default)


def apply_changes(
    path: str | Path = DEFAULT_PATH,
    changes: object = None,
    base_sha256: str = "",
    *,
    expected_uid: int = 0,
    by_id_dir: str | Path = BY_ID_DIR,
) -> str:
    """Change settings in the config and return the new file's hash. Raises ConfigError.

    `base_sha256` is the hash of the file the caller loaded. On any failure the file is untouched."""
    checked = _check_changes(changes)
    p = Path(path)
    read_config_bytes(p, expected_uid)  # refuse unsafe places before touching them
    try:
        with _locked(p.parent):
            data, st = read_config_bytes(p, expected_uid)
            if digest(data) != base_sha256:
                raise ConfigError("the config changed on disk; reload and try again")
            before = _toml_dict(data)
            try:
                if "face.camera.devices" in checked:
                    _check_devices(checked["face.camera.devices"], before, by_id_dir)
                expected = _expected(before, checked)
            except (AttributeError, TypeError, KeyError) as e:  # a section that is not a table
                raise ConfigError("the config file has an unexpected layout; edit it by hand") from e
            parse_config(expected)  # the clearest message for combinations such as pitch_min >= pitch_max
            new = _edit(data.decode("utf-8"), expected, checked).encode("utf-8")
            if len(new) > MAX_CONFIG_BYTES:
                raise ConfigError("the config file would be too large")
            after = _toml_dict(new)
            if after != expected:  # only the requested keys may differ
                raise ConfigError("cannot edit this config file safely; edit it by hand")
            parse_config(after)
            _write(p.with_name(p.name + BACKUP_SUFFIX), data, st)
            _write(p, new, st)
    except OSError as e:
        raise ConfigError(f"cannot write the config: {type(e).__name__}") from e
    return digest(new)
