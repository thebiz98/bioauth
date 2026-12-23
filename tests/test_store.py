import json
import os
from datetime import UTC, datetime

import numpy as np
import pytest

from bioauth.core.errors import TemplateError
from bioauth.core.types import FaceTemplateSet
from bioauth.storage.file_store import FileTemplateStore


def mk(user="alice", n=3, d=4, model="m1"):
    rng = np.random.default_rng(1)
    emb = [rng.standard_normal(d).astype(np.float32) for _ in range(n)]
    return FaceTemplateSet(user, model, emb, datetime.now(UTC))


@pytest.fixture
def store(tmp_path):
    return FileTemplateStore(str(tmp_path / "root"), expected_uid=os.getuid())


def test_roundtrip(store):
    t = mk()
    store.save(t)
    got = store.load("alice")
    assert got.model_id == "m1" and got.user == "alice"
    assert len(got.embeddings) == 3
    for a, b in zip(got.embeddings, t.embeddings):
        assert a.ndim == 1 and a.dtype == np.float32
        np.testing.assert_array_equal(a, b)
    assert got.created == t.created


def test_load_missing(store):
    assert store.load("nobody") is None
    store.save(mk())
    assert store.load("bob") is None


def test_permissions_and_no_tmp(store):
    store.save(mk())
    store.save(mk())  # overwrite
    d = store.root / "alice"
    assert (d.stat().st_mode & 0o777) == 0o700
    assert sorted(p.name for p in d.iterdir()) == ["face.json", "face.npz"]
    for p in d.iterdir():
        assert (p.stat().st_mode & 0o777) == 0o600


def test_stale_tmp_removed(store):
    store.save(mk())
    d = store.root / "alice"
    (d / "face.npz.tmp").write_bytes(b"junk")
    store.save(mk())
    assert not (d / "face.npz.tmp").exists()


def test_json_has_user_and_version(store):
    store.save(mk())
    meta = json.loads((store.root / "alice" / "face.json").read_text())
    assert meta["format_version"] == 1 and meta["user"] == "alice" and meta["model_id"] == "m1"


@pytest.mark.parametrize(
    "bad", ["../x", "a/b", "", ".", "..", "Root", "1abc", "a b", "x" * 33, "a\x00b", "/etc"]
)
def test_bad_usernames(store, bad):
    with pytest.raises(TemplateError):
        store.load(bad)
    with pytest.raises(TemplateError):
        store.delete(bad)
    with pytest.raises(TemplateError):
        store.save(mk(user=bad))


@pytest.mark.parametrize("ok", ["alice", "_svc", "a.b-c_d", "x" * 32])
def test_good_usernames(store, ok):
    store.save(mk(user=ok))
    assert store.load(ok) is not None


def test_wrong_owner(store):
    store.save(mk())
    other = FileTemplateStore(str(store.root), expected_uid=os.getuid() + 1)
    with pytest.raises(TemplateError):
        other.load("alice")


def test_group_readable_dir(store):
    store.save(mk())
    os.chmod(store.root / "alice", 0o750)
    with pytest.raises(TemplateError):
        store.load("alice")


def test_group_readable_file(store):
    store.save(mk())
    os.chmod(store.root / "alice" / "face.npz", 0o640)
    with pytest.raises(TemplateError):
        store.load("alice")


def test_symlinked_file(store, tmp_path):
    store.save(mk())
    f = store.root / "alice" / "face.json"
    real = tmp_path / "real.json"
    real.write_bytes(f.read_bytes())
    os.chmod(real, 0o600)
    f.unlink()
    f.symlink_to(real)
    with pytest.raises(TemplateError):
        store.load("alice")


def test_symlinked_dir(store, tmp_path):
    store.save(mk())
    real = tmp_path / "elsewhere"
    os.rename(store.root / "alice", real)
    (store.root / "alice").symlink_to(real)
    with pytest.raises(TemplateError):
        store.load("alice")


def test_unknown_format_version(store):
    store.save(mk())
    p = store.root / "alice" / "face.json"
    meta = json.loads(p.read_text())
    meta["format_version"] = 99
    p.write_text(json.dumps(meta))
    with pytest.raises(TemplateError):
        store.load("alice")


def test_pickle_refused(store):
    store.save(mk())
    p = store.root / "alice" / "face.npz"
    with open(p, "wb") as f:
        np.savez(f, embeddings=np.array([{"a": 1}], dtype=object))
    with pytest.raises(TemplateError):
        store.load("alice")


def test_corrupt_json(store):
    store.save(mk())
    (store.root / "alice" / "face.json").write_text("{not json")
    with pytest.raises(TemplateError):
        store.load("alice")


def test_corrupt_npz(store):
    store.save(mk())
    (store.root / "alice" / "face.npz").write_bytes(b"garbage")
    with pytest.raises(TemplateError):
        store.load("alice")


def test_nonfinite_and_wrong_shape(store):
    store.save(mk())
    p = store.root / "alice" / "face.npz"
    with open(p, "wb") as f:
        np.savez(f, embeddings=np.array([[np.nan, 1.0]], dtype=np.float32))
    with pytest.raises(TemplateError):
        store.load("alice")
    with open(p, "wb") as f:
        np.savez(f, embeddings=np.ones(4, dtype=np.float32))
    with pytest.raises(TemplateError):
        store.load("alice")


def test_missing_one_file(store):
    store.save(mk())
    (store.root / "alice" / "face.npz").unlink()
    with pytest.raises(TemplateError):
        store.load("alice")


def test_delete(store):
    store.save(mk())
    store.delete("alice")
    assert store.load("alice") is None
    assert not (store.root / "alice").exists()
    store.delete("alice")  # missing is fine


def test_world_writable_root_refused(tmp_path):
    import os

    from bioauth.core.errors import TemplateError
    from bioauth.storage.file_store import FileTemplateStore

    root = tmp_path / "store"
    root.mkdir()
    os.chmod(root, 0o777)
    store = FileTemplateStore(str(root), expected_uid=os.getuid())
    with pytest.raises(TemplateError):
        store.load("alice")


def _edit_meta(store, **changes):
    p = store.root / "alice" / "face.json"
    meta = json.loads(p.read_text())
    meta.update(changes)
    p.write_text(json.dumps({k: v for k, v in meta.items() if v is not ...}))


def test_batches_roundtrip(store):
    t = mk(n=5)
    t.batches = [2, 3]
    store.save(t)
    assert store.load("alice").batches == [2, 3]
    assert json.loads((store.root / "alice" / "face.json").read_text())["format_version"] == 1


@pytest.mark.parametrize("n", [3, 16, 30])
def test_old_template_without_batches_is_all_base(store, n):
    store.save(mk(n=n))
    _edit_meta(store, batches=...)
    assert store.load("alice").batches == [n]


@pytest.mark.parametrize("bad", [None, "3", 3, [], [1, 1], [4], [0, 3], [True, 2], [1.5, 1.5], [[3]], {}])
def test_bad_batches_do_not_lock_out(store, bad):
    store.save(mk())
    _edit_meta(store, batches=bad)
    got = store.load("alice")
    assert got.batches == [3] and len(got.embeddings) == 3


def test_save_normalises_stale_batches(store):
    t = mk()
    t.embeddings.append(t.embeddings[0])  # batches no longer add up
    store.save(t)
    assert json.loads((store.root / "alice" / "face.json").read_text())["batches"] == [4]
