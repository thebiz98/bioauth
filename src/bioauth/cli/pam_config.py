"""Safe, idempotent editing of /etc/pam.d/<service> (LLD section 12).

Deviation from the LLD: the block goes immediately before `@include common-auth` when present
(otherwise before the first `auth` line), so earlier checks such as pam_nologin stay in force.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Callable
from pathlib import Path

from bioauth.core.errors import BioauthError

PAM_DIR = "/etc/pam.d"
DEFAULT_ENTRY = "/opt/bioauth/venv/bin/bioauth-pam"
START = "# >>> bioauth"
END = "# <<< bioauth"
BAK_SUFFIX = ".bioauth.bak"
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_INCLUDE_RE = re.compile(r"^\s*@include\s+common-auth\s*$")


class PamConfigError(BioauthError):
    """A PAM file could not be (or must not be) edited."""


def block(entry: str) -> str:
    return f"{START}\nauth [success=done default=ignore] pam_exec.so quiet {entry}\n{END}\n"


def check_entry_default(entry: str) -> None:
    """The PAM entry executable must exist, be a regular file, root-owned and not group/world-writable."""
    try:
        st = os.stat(entry)
    except OSError as e:
        raise PamConfigError(f"PAM entry not found: {entry}") from e
    if not stat.S_ISREG(st.st_mode):
        raise PamConfigError(f"PAM entry is not a regular file: {entry}")
    if st.st_uid != 0:
        raise PamConfigError(f"PAM entry must be owned by root: {entry}")
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise PamConfigError(f"PAM entry must not be group/world-writable: {entry}")


def _target(service: str, pam_dir: str | Path) -> Path:
    if not isinstance(service, str) or not _NAME_RE.match(service):
        raise PamConfigError("invalid service name")
    if service.startswith("common-"):
        raise PamConfigError("refusing to edit common-* files")
    if service.endswith(BAK_SUFFIX) or service.endswith(".tmp"):
        raise PamConfigError("invalid service name")
    base = Path(pam_dir)
    path = base / service
    if path.parent != base:
        raise PamConfigError("invalid service name")
    return path


def _read(path: Path) -> tuple[str, os.stat_result]:
    try:
        st = os.lstat(path)
    except FileNotFoundError as e:
        raise PamConfigError(f"no such PAM service file: {path.name}") from e
    if stat.S_ISLNK(st.st_mode):
        raise PamConfigError("refusing to edit a symlink")
    if not stat.S_ISREG(st.st_mode):
        raise PamConfigError("not a regular file")
    data = path.read_bytes().decode("utf-8", errors="surrogateescape")
    return data, st


def _find_block(lines: list[str]) -> tuple[int, int] | None:
    """(start, end) line indexes of the marked block, None if absent. Malformed -> PamConfigError."""
    starts = [i for i, ln in enumerate(lines) if ln.strip() == START]
    ends = [i for i, ln in enumerate(lines) if ln.strip() == END]
    if not starts and not ends:
        return None
    if len(starts) != 1 or len(ends) != 1 or ends[0] < starts[0]:
        raise PamConfigError("malformed bioauth markers; fix the file by hand")
    return starts[0], ends[0]


def _insert_index(lines: list[str]) -> int:
    for i, ln in enumerate(lines):
        if _INCLUDE_RE.match(ln):
            return i
    for i, ln in enumerate(lines):
        toks = ln.split()
        if toks and not toks[0].startswith("#") and toks[0] == "auth":
            return i
    raise PamConfigError("no `@include common-auth` or `auth` line found; refusing to guess")


def _chown_default(path: str | Path, uid: int, gid: int) -> None:
    if os.geteuid() == 0:
        os.chown(path, uid, gid)


def _atomic_write(
    path: Path, data: str, st: os.stat_result, chown: Callable[[str | Path, int, int], None]
) -> None:
    tmp = path.with_name(path.name + ".bioauth.tmp")
    try:
        os.unlink(tmp)
    except FileNotFoundError:
        pass
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data.encode("utf-8", errors="surrogateescape"))
            f.flush()
            os.fchmod(f.fileno(), stat.S_IMODE(st.st_mode))
            os.fsync(f.fileno())
        chown(tmp, st.st_uid, st.st_gid)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def status(service: str, *, pam_dir: str | Path = PAM_DIR) -> bool:
    data, _ = _read(_target(service, pam_dir))
    return _find_block(data.splitlines(keepends=True)) is not None


def list_enabled(*, pam_dir: str | Path = PAM_DIR) -> list[str]:
    """Services in pam_dir whose file contains a bioauth block (unreadable/odd files are skipped)."""
    out = []
    try:
        names = sorted(os.listdir(pam_dir))
    except OSError:
        return out
    for name in names:
        try:
            if status(name, pam_dir=pam_dir):
                out.append(name)
        except PamConfigError:
            continue
        except OSError:
            continue
    return out


def enable(
    service: str,
    *,
    pam_dir: str | Path = PAM_DIR,
    entry: str = DEFAULT_ENTRY,
    check_entry: Callable[[str], None] = check_entry_default,
    chown: Callable[[str | Path, int, int], None] = _chown_default,
) -> bool:
    """Add the bioauth block. Returns True if the file changed, False if already enabled."""
    path = _target(service, pam_dir)
    data, st = _read(path)
    lines = data.splitlines(keepends=True)
    if _find_block(lines) is not None:
        return False
    if not entry or any(c.isspace() for c in entry) or not entry.startswith("/"):
        raise PamConfigError("PAM entry must be an absolute path without whitespace")
    check_entry(entry)
    idx = _insert_index(lines)
    new = "".join(lines[:idx]) + block(entry) + "".join(lines[idx:])
    bak = path.with_name(path.name + BAK_SUFFIX)
    if not os.path.lexists(bak):
        _atomic_write(bak, data, st, chown)
    _atomic_write(path, new, st, chown)
    return True


def disable(
    service: str,
    *,
    pam_dir: str | Path = PAM_DIR,
    chown: Callable[[str | Path, int, int], None] = _chown_default,
) -> bool:
    """Remove the bioauth block. Returns True if the file changed, False if it was absent."""
    path = _target(service, pam_dir)
    data, st = _read(path)
    lines = data.splitlines(keepends=True)
    span = _find_block(lines)
    if span is None:
        return False
    s, e = span
    _atomic_write(path, "".join(lines[:s] + lines[e + 1 :]), st, chown)
    return True
