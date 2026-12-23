"""File-backed TemplateStore: `<root>/<user>/face.npz` + `face.json`.

Security model: root-owned, dir 0700, files 0600. `load` refuses anything not owned by
`expected_uid` (default 0 = root), anything accessible by group/other, and symlinks.
Tests pass `expected_uid=os.getuid()`; there is no separate `require_root` switch.
"""

from __future__ import annotations

import json
import os
import re
import stat
from datetime import datetime
from pathlib import Path

import numpy as np

from bioauth.core.errors import TemplateError
from bioauth.core.types import FaceTemplateSet, normalize_batches

FORMAT_VERSION = 1
_USER_RE = re.compile(r"^[a-z_][a-z0-9_.-]{0,31}$")
_NPZ = "face.npz"
_JSON = "face.json"


def validate_user(user: str) -> str:
    if not isinstance(user, str) or user in (".", "..") or "/" in user or not _USER_RE.match(user):
        raise TemplateError("invalid user name")
    return user


class FileTemplateStore:
    def __init__(self, root: str = "/var/lib/bioauth", *, expected_uid: int = 0):
        self.root = Path(root)
        self.expected_uid = expected_uid

    def _dir(self, user: str) -> Path:
        return self.root / validate_user(user)

    # ------------------------------------------------------------ save
    def save(self, tpl: FaceTemplateSet) -> None:
        d = self._dir(tpl.user)
        try:
            if not self.root.exists():
                self.root.mkdir(mode=0o755, parents=True)
            d.mkdir(mode=0o700, exist_ok=True)
            os.chmod(d, 0o700)
            arr = np.asarray(tpl.embeddings, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[0] < 1 or not np.isfinite(arr).all():
                raise TemplateError("invalid embeddings")
            meta = {
                "model_id": tpl.model_id,
                "format_version": FORMAT_VERSION,
                "created": tpl.created.isoformat(),
                "user": tpl.user,
                "batches": normalize_batches(tpl.batches, len(arr)),
            }
            self._write(d / _NPZ, lambda f: np.savez(f, embeddings=arr))
            self._write(d / _JSON, lambda f: f.write(json.dumps(meta).encode()))
            self._fsync_dir(d)
        except TemplateError:
            raise
        except OSError as e:
            raise TemplateError(f"cannot write template: {type(e).__name__}") from e

    @staticmethod
    def _write(path: Path, writer) -> None:
        tmp = path.with_name(path.name + ".tmp")
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            with os.fdopen(fd, "wb") as f:
                writer(f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @staticmethod
    def _fsync_dir(d: Path) -> None:
        fd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    # ------------------------------------------------------------ load
    def _check(self, path: Path, *, is_dir: bool) -> None:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode):
            raise TemplateError("symlink refused")
        if is_dir != stat.S_ISDIR(st.st_mode) or (not is_dir and not stat.S_ISREG(st.st_mode)):
            raise TemplateError("unexpected file type")
        if st.st_uid != self.expected_uid:
            raise TemplateError("wrong owner")
        if st.st_mode & 0o077:
            raise TemplateError("unsafe permissions")

    def _check_root(self) -> None:
        """The store root must be owned by expected_uid and not writable by group/other."""
        st = os.lstat(self.root)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise TemplateError("store root is not a directory")
        if st.st_uid != self.expected_uid:
            raise TemplateError("store root has wrong owner")
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise TemplateError("store root is group/world-writable")

    def load(self, user: str) -> FaceTemplateSet | None:
        d = self._dir(user)
        try:
            try:
                self._check_root()
                self._check(d, is_dir=True)
            except FileNotFoundError:
                return None
            npz, js = d / _NPZ, d / _JSON
            if not npz.exists() and not js.exists() and not os.path.lexists(npz) and not os.path.lexists(js):
                return None
            try:
                self._check(npz, is_dir=False)
                self._check(js, is_dir=False)
            except FileNotFoundError as e:
                raise TemplateError("incomplete template") from e
            meta = json.loads(js.read_text())
            if not isinstance(meta, dict) or meta.get("format_version") != FORMAT_VERSION:
                raise TemplateError("unsupported format_version")
            model_id = meta["model_id"]
            created = datetime.fromisoformat(meta["created"])
            if not isinstance(model_id, str):
                raise TemplateError("bad model_id")
            with np.load(npz, allow_pickle=False) as z:
                arr = z["embeddings"]
            if arr.ndim != 2 or arr.shape[0] < 1 or arr.dtype.kind != "f" or not np.isfinite(arr).all():
                raise TemplateError("invalid embeddings")
            arr = arr.astype(np.float32)
            return FaceTemplateSet(
                user=user,
                model_id=model_id,
                embeddings=[row.copy() for row in arr],
                created=created,
                format_version=FORMAT_VERSION,
                # Optional; the two files are replaced one at a time, so a stale list is not an error.
                batches=meta.get("batches"),
            )
        except TemplateError:
            raise
        except Exception as e:  # corrupt json/npz, OS errors, pickle refusal, ...
            raise TemplateError(f"cannot read template: {type(e).__name__}") from e

    # ---------------------------------------------------------- delete
    def delete(self, user: str) -> None:
        d = self._dir(user)
        for name in (_NPZ, _JSON, _NPZ + ".tmp", _JSON + ".tmp"):
            try:
                os.unlink(d / name)
            except FileNotFoundError:
                pass
            except OSError as e:
                raise TemplateError(f"cannot delete template: {type(e).__name__}") from e
        try:
            d.rmdir()
        except OSError:
            pass


__all__ = ["FileTemplateStore", "validate_user"]
