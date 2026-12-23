"""The root helper, driven over real pipes with fake camera, store and PAM directory."""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import sys
import threading
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest

from bioauth.admin import helper
from bioauth.admin.config_edit import digest
from bioauth.cli.main import main as cli_main
from bioauth.core.types import AuthResult, FaceTemplateSet, Outcome
from bioauth.face.modality import FaceModality
from tests.fakes import (
    FakeCamera,
    FakeDetector,
    FakeEmbedder,
    MemoryStore,
    make_box,
    make_frame,
)

UID = os.getuid()
USER = "alice"
CONFIG = """\
[general]
timeout_seconds = 4.0
[policy.services]
gdm-password = "lockscreen_only"
sudo = "allow"
[face.liveness]
enabled = false
"""
PAM = "auth requisite pam_nologin.so\n@include common-auth\n"
MODEL = "fake-model"


def vectors(n=8, dim=16, seed=1):
    base = np.zeros(dim)
    base[0] = 1.0
    out = []
    rng = np.random.default_rng(seed)
    for _ in range(n):
        v = base + rng.normal(0, 0.12, dim)
        out.append([float(x) for x in (v / np.linalg.norm(v)).astype(np.float32)])
    return out


class Env:
    def __init__(self, tmp_path):
        etc = tmp_path / "etc"
        etc.mkdir(mode=0o755)
        self.config = etc / "config.toml"
        self.write_config(CONFIG)
        self.pam = tmp_path / "pam.d"
        self.pam.mkdir()
        for name in ("gdm-password", "sudo"):
            (self.pam / name).write_text(PAM)
        self.store = MemoryStore()
        self.modality = None  # set to replace the face modality
        self.kw = {}

    def write_config(self, text):
        self.config.write_text(text)
        self.config.chmod(0o644)

    def enroll(self, model=MODEL):
        emb = [np.asarray(v, dtype=np.float32) for v in vectors()]
        self.store.save(FaceTemplateSet(USER, model, emb, datetime.now(UTC)))

    def build_modality(self, cfg):
        if self.modality is not None:
            return self.modality
        emb = FakeEmbedder([vectors()[0]], model_id=MODEL)
        return FaceModality(
            FakeCamera([make_frame(128, 480, 640)], repeat_last=True),
            FakeDetector([[make_box(100, 100, 300, 300)]], repeat_last=True),
            emb,
            self.store,
            cfg.face,
            cfg.general,
        )

    def deps(self, stdin, stdout, **kw):
        values = dict(
            env={"PKEXEC_UID": "1000"},
            geteuid=lambda: 0,
            getpwuid=lambda uid: SimpleNamespace(pw_name=USER),
            stdin_fd=stdin,
            stdout_fd=stdout,
            config_path=str(self.config),
            config_uid=UID,
            pam_dir=str(self.pam),
            check_entry=lambda entry: None,
            build_store=lambda cfg: self.store,
            build_modality=self.build_modality,
            model_id=lambda cfg: MODEL,
            stop_seconds=0.2,
        )
        return helper.Deps(**{**values, **self.kw, **kw})


class Session:
    """`helper.serve` in a thread, talking through two pipes."""

    def __init__(self, fake, **kw):
        self.in_r, self.in_w = os.pipe()
        self.out_r, self.out_w = os.pipe()
        self.result = None
        self.next_id = 0
        self.frames = []
        self.buf = b""

        def target():
            self.result = helper.serve(fake.deps(self.in_r, self.out_w, **kw))
            os.close(self.out_w)

        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()
        self.hello = self.read()

    def read(self):
        while b"\n" not in self.buf:
            chunk = os.read(self.out_r, 65536)
            if not chunk:
                return None
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line)

    def raw(self, data: bytes):
        os.write(self.in_w, data)

    def send(self, cmd, **args):
        self.next_id += 1
        self.raw(json.dumps({"id": self.next_id, "cmd": cmd, **args}).encode() + b"\n")
        return self.next_id

    def answer(self, rid):
        while True:
            m = self.read()
            assert m is not None, "helper closed the pipe"
            if "event" in m:
                self.frames.append(m)
            elif m["id"] == rid:
                return m

    def call(self, cmd, **args):
        return self.answer(self.send(cmd, **args))

    def close(self):
        if self.in_w is not None:
            os.close(self.in_w)
            self.in_w = None
        self.thread.join(3)
        assert not self.thread.is_alive()
        return self.result


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


@pytest.fixture
def start(env):
    sessions = []

    def _start(**kw):
        sessions.append(Session(env, **kw))
        return sessions[-1]

    yield _start
    for s in sessions:
        s.close()


@pytest.mark.parametrize(
    "kw",
    [
        {"env": {}},
        {"env": {"SUDO_UID": "1000", "SUDO_USER": USER}},
        {"env": {"PKEXEC_UID": "0"}},
        {"env": {"PKEXEC_UID": "000"}},
        {"env": {"PKEXEC_UID": "abc"}},
        {"env": {"PKEXEC_UID": "-1"}},
        {"env": {"PKEXEC_UID": " 1000"}},
        {"env": {"PKEXEC_UID": "9" * 40}},
        {"getpwuid": lambda uid: (_ for _ in ()).throw(KeyError(uid))},
        {"getpwuid": lambda uid: SimpleNamespace(pw_name="../etc")},
        {"geteuid": lambda: 1000},
    ],
)
def test_refuses_to_start(start, kw):
    s = start(**kw)
    assert s.hello["id"] == 0 and s.hello["ok"] is False and "Traceback" not in s.hello["error"]
    assert s.close() == (1, False)


@pytest.mark.parametrize(
    "text",
    [
        '[policy.services]\npolkit-1 = "allow"\n',
        '[policy]\nrequire_locked = false\n[policy.services]\npolkit-1 = "lockscreen_only"\n',
        '[policy.services]\npolkit-1 = "lockscreen_only"\n',  # LockedHint can be set by the session itself
    ],
)
def test_refuses_face_approved_polkit(env, start, text):
    env.write_config(text)
    s = start()
    assert s.hello["ok"] is False and "polkit-1" in s.hello["error"]


def test_status_save_and_remove(env, start):
    s = start()
    assert s.hello == {"id": 0, "event": "ready", "data": {"protocol": 1}}
    data = s.call("status")["data"]
    assert not data["enrolled"] and data["config_error"] == ""
    assert data["services"]["gdm-password"] == {"rule": "lockscreen_only", "enabled": False}
    r = s.call("save_samples", model_id=MODEL, vectors=vectors(), mode="replace")
    assert r["data"] == {"samples": 8, "batches": [8]}
    r = s.call("save_samples", model_id=MODEL, vectors=vectors(seed=2), mode="add")
    assert r["data"] == {"samples": 16, "batches": [8, 8]}
    data = s.call("status")["data"]
    assert data["enrolled"] and data["model_ok"] and data["samples"] == 16
    assert list(env.store.data) == [USER]
    assert s.call("remove_samples")["ok"] and not env.store.data


@pytest.mark.parametrize(
    "cmd,args",
    [
        ("nope", {}),
        ("__init__", {}),
        ("store", {}),
        ("status", {"user": "root"}),
        ("save_samples", {}),
        ("save_samples", {"model_id": MODEL, "vectors": vectors(), "mode": "replace", "user": "bob"}),
        ("save_samples", {"model_id": MODEL, "vectors": "x", "mode": "replace"}),
        ("save_samples", {"model_id": MODEL, "vectors": vectors(), "mode": "merge"}),
        ("save_samples", {"model_id": "other", "vectors": vectors(), "mode": "replace"}),
        ("save_samples", {"model_id": MODEL, "vectors": vectors(7), "mode": "replace"}),
        ("save_samples", {"model_id": MODEL, "vectors": [["a"] * 4] * 8, "mode": "replace"}),
        ("save_config", {"changes": {}, "base_sha256": "x"}),
        ("save_config", {"changes": [], "base_sha256": "x"}),
        ("set_service", {"service": "gdm-password", "enabled": 1}),
        ("set_service", {"service": "sudo", "enabled": True}),
        ("set_service", {"service": "sudo", "enabled": False}),
        ("set_service", {"service": "../sudo", "enabled": False}),
        ("set_service", {"service": "polkit-1", "enabled": True}),
    ],
)
def test_bad_requests_are_answered_and_change_nothing(env, start, cmd, args):
    s = start()
    r = s.call(cmd, **args)
    assert r["ok"] is False and r["error"] and "Traceback" not in r["error"]
    assert s.call("status")["ok"]
    assert not env.store.data and (env.pam / "sudo").read_text() == PAM


@pytest.mark.parametrize("data", [b"garbage\n", b"x" * 70000, b'{"id":1}\n', b"[" * 5000 + b"\n"])
def test_malformed_or_oversized_ends_the_session(start, data):
    s = start()
    s.raw(data)
    r = s.read()
    assert r["id"] is None and r["ok"] is False
    assert s.read() is None and s.close() == (1, False)


def test_save_config(env, start):
    s = start()
    for changes in (
        {"policy.allow_root": True},
        {"face.liveness.enabled": False},
        {"face.store.root": "/tmp/x"},
        {"face.match_threshold": 0.1},
    ):
        assert not s.call("save_config", changes=changes, base_sha256=digest(env.config.read_bytes()))["ok"]
    assert env.config.read_text() == CONFIG
    stale = s.call("save_config", changes={"face.match_threshold": 0.6}, base_sha256="0" * 64)
    assert "changed on disk" in stale["error"]
    r = s.call("save_config", changes={"face.match_threshold": 0.6}, base_sha256=digest(CONFIG.encode()))
    assert r["data"]["sha256"] == digest(env.config.read_bytes())


def test_set_service(env, start):
    s = start()
    enable = dict(service="gdm-password", enabled=True)
    assert "enroll" in s.call("set_service", **enable)["error"]
    env.enroll(model="old-model")
    assert "different face model" in s.call("set_service", **enable)["error"]
    env.enroll()
    assert s.call("set_service", **enable)["data"] == {"enabled": True, "changed": True}
    assert "bioauth-pam" in (env.pam / "gdm-password").read_text()
    env.write_config("broken [")  # disabling works whatever the config says
    assert s.call("set_service", service="gdm-password", enabled=False)["data"]["changed"]
    assert (env.pam / "gdm-password").read_text() == PAM


@pytest.mark.parametrize(
    "text,expected",
    [
        ("[policy.services]\n", "lockscreen_only"),
        ('[policy.services]\ngdm-password = "allow"\n', "lockscreen_only"),
        (CONFIG + "[face]\nenabled = false\n", "turned off"),
    ],
)
def test_enabling_needs_a_suitable_config(env, start, text, expected):
    env.enroll()
    env.write_config(text)
    assert expected in start().call("set_service", service="gdm-password", enabled=True)["error"]
    assert (env.pam / "gdm-password").read_text() == PAM


@pytest.mark.parametrize("breakage", ["syntax", "mode", "missing", "types"])
def test_broken_config_mode(env, start, breakage):
    env.enroll()
    if breakage == "syntax":
        env.write_config("nope [")
    elif breakage == "types":
        env.write_config("[policy.services]\nsudo = []\n")
    elif breakage == "mode":
        env.config.chmod(0o666)
    else:
        env.config.unlink()
    s = start()
    assert s.hello["event"] == "ready"
    assert s.call("status")["data"]["config_error"]
    for cmd, args in (
        ("test_unlock", {}),
        ("save_samples", {"model_id": MODEL, "vectors": vectors(), "mode": "replace"}),
        ("save_config", {"changes": {"face.match_threshold": 0.6}, "base_sha256": "x"}),
        ("set_service", {"service": "gdm-password", "enabled": True}),
        ("remove_samples", {}),
    ):
        assert "missing or invalid" in s.call(cmd, **args)["error"]
    assert s.call("cancel")["data"] == {"cancelled": False}
    assert s.call("set_service", service="gdm-password", enabled=False)["ok"]
    assert env.store.data


def test_unlock_with_frames(env, start):
    env.enroll()
    s = start()
    rid = s.send("test_unlock")
    r = s.answer(rid)
    assert r["data"]["matched"] and r["data"]["outcome"] == "match" and r["data"]["score"] > 0.9
    assert r["data"]["ms"] >= 0 and "frames=" in r["data"]["detail"]
    frame = s.frames[0]
    assert frame["id"] == rid and frame["event"] == "frame"
    d = frame["data"]
    assert (d["w"], d["h"]) == (320, 240) and d["boxes"] == [[50, 50, 150, 150, 0.99]]
    assert base64.b64decode(d["jpeg"]).startswith(b"\xff\xd8")


class Quick:
    """A modality showing three frames at once, the last with a liveness score."""

    def authenticate(self, req, cancel):
        for live in (None, None, 0.61):
            self.on_view(make_frame(128, 48, 64), [], {"score": 0.9, "liveness": live})
        return AuthResult("face", Outcome.NO_MATCH)


def test_a_liveness_score_is_never_dropped_by_the_frame_limit(env, start):
    env.modality = Quick()
    s = start()
    s.answer(s.send("test_unlock"))
    assert [f["data"]["liveness"] for f in s.frames] == [None, 0.61]


class Slow:
    """A modality that waits for cancel, or ignores it like a hung camera."""

    def __init__(self, obey=True, seconds=2.0):
        self.obey, self.seconds = obey, seconds
        self.release = threading.Event()
        self.cancelled = False

    def authenticate(self, req, cancel):
        if self.obey:
            self.cancelled = cancel.wait(self.seconds)
        else:
            self.release.wait(self.seconds)
        return AuthResult("face", Outcome.CANCELLED if self.cancelled else Outcome.TIMEOUT)


def test_busy_then_cancel(env, start):
    env.modality = Slow()
    s = start()
    rid = s.send("test_unlock")
    for cmd in ("status", "test_unlock", "remove_samples"):
        assert "busy" in s.call(cmd)["error"]
    cid = s.send("cancel")
    seen = {m["id"]: m for m in (s.read(), s.read())}
    assert seen[cid]["data"] == {"cancelled": True} and seen[rid]["data"]["outcome"] == "cancelled"
    assert s.call("status")["ok"]


def test_end_of_input_cancels_a_test(env, start):
    env.modality = slow = Slow()
    s = start()
    s.send("test_unlock")
    assert "busy" in s.call("status")["error"]
    assert s.close() == (0, False) and slow.cancelled


@pytest.mark.parametrize("end", ["eof", "cancel", "overrun"])
def test_hung_camera_does_not_hang_the_helper(env, start, end):
    env.modality = slow = Slow(obey=False)
    if end == "overrun":
        env.write_config("[general]\ntimeout_seconds = 0.05\nno_face_abort_seconds = 0.05\n")
    s = start(overrun_seconds=0.05 if end == "overrun" else 30.0)
    rid = s.send("test_unlock")
    if end == "eof":
        assert s.close() == (0, True)
    else:
        if end == "cancel":
            assert s.call("cancel")["ok"]
        assert "did not respond" in s.answer(rid)["error"]
        assert s.close() == (1, True)
    slow.release.set()


def test_idle_exit_and_no_idle_during_a_test(env, start):
    env.modality = Slow(seconds=0.3)
    s = start(idle_seconds=0.15)
    assert s.call("test_unlock")["data"]["outcome"] == "timeout"  # ran longer than the idle limit
    assert s.read() is None  # then idle, with stdin still open
    s.thread.join(1)
    assert s.result == (0, False)


def test_modality_build_errors_are_reported(env, start):
    def boom(cfg):
        raise RuntimeError("secret detail")

    s = start(build_modality=boom)
    assert s.call("test_unlock")["error"] == "internal error (RuntimeError)"


def test_log_has_no_vectors_or_values(env, start, caplog, monkeypatch):
    logger = logging.getLogger("bioauth")
    monkeypatch.setattr(logger, "propagate", True)
    caplog.set_level(logging.INFO, logger="bioauth")
    s = start()
    s.call("save_samples", model_id=MODEL, vectors=vectors(), mode="replace")
    s.call("save_config", changes={"face.match_threshold": 0.6125}, base_sha256=digest(CONFIG.encode()))
    s.call("set_service", service="gdm-password", enabled=True)
    s.call("remove_samples")
    s.close()
    text = caplog.text
    for action in ("save_samples", "save_config", "enable_service:gdm-password", "remove_samples"):
        assert f"gui-helper user={USER} action={action} result=ok" in text
    assert "0.6125" not in text and str(vectors()[0][1])[:8] not in text


def test_run_keeps_stray_output_off_the_protocol(tmp_path):
    """The real process entry, with a command that prints to stdout in the middle of a session."""
    code = """
import os, sys
from bioauth.admin import helper

def status(self):
    print("stray print")
    os.write(1, b"stray write\\n")
    return {"cwd_path": os.environ["PATH"], "env": "BIOAUTH_CONFIG" in os.environ}

helper.Helper._status = status
helper.Helper.load_config = lambda self: (None, "x")
helper.caller = lambda deps: "alice"
sys.exit(helper.run())
"""
    p = subprocess.run(
        [sys.executable, "-c", code],
        input=b'{"id":1,"cmd":"status"}\n',
        capture_output=True,
        timeout=20,
        env={**os.environ, "BIOAUTH_CONFIG": "/nonexistent"},
    )
    lines = [json.loads(x) for x in p.stdout.splitlines()]
    assert p.returncode == 0 and len(lines) == 2
    assert lines[1]["data"] == {"cwd_path": helper.SAFE_PATH, "env": False}
    assert b"stray print" in p.stderr and b"stray write" in p.stderr


def test_cli_end_to_end_refuses_without_root():
    p = subprocess.run(
        [sys.executable, "-m", "bioauth.cli.main", "gui-helper"],
        input=b"",
        capture_output=True,
        timeout=20,
        env={k: v for k, v in os.environ.items() if k != "PKEXEC_UID"},
    )
    assert p.returncode == 1 and json.loads(p.stdout)["ok"] is False


def test_cli_refuses_config(capsys):
    assert cli_main(["--config", "/x", "gui-helper"]) == 2
    assert capsys.readouterr().out == ""


def test_cli_ignores_env_config(monkeypatch):
    monkeypatch.setattr(helper, "run", lambda: 7)
    assert cli_main(["gui-helper"], env={"BIOAUTH_CONFIG": "/x"}) == 7


def test_expected_model_id_needs_no_model_file():
    cfg = helper.Config()
    assert helper.expected_model_id(cfg) == "sface-2021dec"


def test_admin_never_imports_qt():
    code = (
        "import sys, bioauth.admin.helper\n"
        "sys.exit(any(n.split('.')[0] in ('PySide6', 'cv2', 'tomlkit') for n in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
