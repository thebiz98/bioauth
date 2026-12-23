"""HelperClient against a small fake helper, and once against the real `admin.helper`."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from bioauth.gui import helper_client  # noqa: E402
from bioauth.gui.helper_client import DENIED, DISMISSED, HelperClient  # noqa: E402

FAKE = r"""
import json, os, sys, time
mode, log = sys.argv[1], sys.argv[2]
with open(log, "a") as f:
    f.write("start\n")
def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
if mode == "dismissed":
    sys.exit(126)
if mode == "denied":
    sys.exit(127)
if mode == "refuse":
    send({"id": 0, "ok": False, "error": "no polkit-1 rules please"})
    sys.exit(1)
if mode == "slow":
    time.sleep(0.2)
sys.stderr.write("noise\n" * 5000 + "last words\n")
sys.stderr.flush()
send({"id": 0, "event": "ready", "data": {"protocol": 1}})
for line in sys.stdin:
    req = json.loads(line)
    rid, cmd = req.pop("id"), req.pop("cmd")
    if cmd == "crash":
        sys.exit(3)
    elif cmd == "huge":
        sys.stdout.write("x" * 300000)
        sys.stdout.flush()
        time.sleep(1)
    elif cmd == "junk":
        sys.stdout.write("not json\n")
        sys.stdout.flush()
    elif cmd == "frames":
        send({"id": rid, "event": "frame", "data": {"n": 1}})
        send({"id": rid, "event": "frame", "data": {"n": 2}})
        send({"id": rid, "ok": True, "data": {}})
    elif cmd == "fail":
        send({"id": rid, "ok": False, "error": "busy"})
    else:
        send({"id": rid, "ok": True, "data": {"cmd": cmd, **req}})
with open(log, "a") as f:
    f.write("eof\n")
"""


def wait(qapp, done, seconds: float = 5.0) -> None:
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "timed out"
        qapp.processEvents()
        time.sleep(0.002)


@pytest.fixture
def make(qapp, tmp_path):
    script = tmp_path / "fake_helper.py"
    script.write_text(FAKE)
    log = tmp_path / "log"
    clients = []

    def _make(mode: str = "ok") -> HelperClient:
        client = HelperClient([sys.executable, str(script), mode, str(log)])
        client.log = lambda: log.read_text().split()
        clients.append(client)
        return client

    yield _make
    for c in clients:
        c.shutdown()
        c.drain()


def collect(client: HelperClient, cmd: str, out: list, **args) -> None:
    client.request(cmd, lambda data, error: out.append((cmd, data, error)), **args)


def test_queues_until_ready_and_matches_answers(qapp, make) -> None:
    client, got = make("slow"), []
    collect(client, "one", got, x=1)
    collect(client, "two", got)
    assert not client.ready and client.busy()
    wait(qapp, lambda: len(got) == 2)
    assert got == [("one", {"cmd": "one", "x": 1}, ""), ("two", {"cmd": "two"}, "")]
    assert client.ready and not client.busy() and client.log() == ["start"]
    assert len(client.stderr_lines) <= 20 and "last words" in client.stderr_lines


def test_errors_and_frames(qapp, make) -> None:
    client, got, frames = make(), [], []
    client.frame.connect(frames.append)
    collect(client, "fail", got)
    collect(client, "frames", got)
    wait(qapp, lambda: len(got) == 2)
    assert got[0] == ("fail", None, "busy") and frames == [{"n": 1}, {"n": 2}]


@pytest.mark.parametrize(
    "mode,message",
    [("dismissed", DISMISSED), ("denied", DENIED), ("refuse", "no polkit-1 rules please")],
)
def test_helper_that_does_not_start(qapp, make, mode, message) -> None:
    client, got = make(mode), []
    collect(client, "status", got)
    collect(client, "status", got)
    wait(qapp, lambda: len(got) == 2)
    assert got == [("status", None, message)] * 2 and not client.ready and client.log() == ["start"]
    collect(client, "status", got)  # the next request asks again
    wait(qapp, lambda: len(got) == 3)
    assert client.log() == ["start", "start"]


@pytest.mark.parametrize(
    "cmd,word", [("crash", "stopped unexpectedly"), ("huge", "too much"), ("junk", "understand")]
)
def test_broken_helper_fails_once_and_restarts(qapp, make, cmd, word) -> None:
    client, got = make(), []
    collect(client, cmd, got)
    collect(client, "after", got)
    wait(qapp, lambda: len(got) == 2)
    assert all(data is None and word in error for _, data, error in got)
    collect(client, "again", got)
    wait(qapp, lambda: len(got) == 3)
    assert got[-1][1] == {"cmd": "again"} and client.log().count("start") == 2
    assert len(got) == 3


def test_a_callback_may_send_the_next_request(qapp, make) -> None:
    client, got = make("denied"), []
    client.request("a", lambda d, e: collect(client, "b", got))
    wait(qapp, lambda: got)
    assert got == [("b", None, DENIED)]


def test_shutdown_closes_stdin_without_callbacks(qapp, make) -> None:
    client, got = make(), []
    collect(client, "one", got)
    wait(qapp, lambda: got)
    proc = client._proc
    client.shutdown()
    assert proc.state() == proc.ProcessState.NotRunning and client.log() == ["start", "eof"]
    assert not client.ready and len(got) == 1


def test_too_large_a_request_is_not_sent(make) -> None:
    client, got = make(), []
    collect(client, "save", got, blob="x" * 70000)
    assert got[0][1] is None and client._proc is None


def test_default_command_is_the_installed_script(qapp, monkeypatch) -> None:
    monkeypatch.setenv("PATH", "/tmp")
    assert helper_client.HELPER_PATH == "/opt/bioauth/venv/bin/bioauth"
    monkeypatch.setattr(helper_client.os.path, "isfile", lambda p: True)
    assert HelperClient()._resolve() == (
        ["/usr/bin/pkexec", "/opt/bioauth/venv/bin/bioauth", "gui-helper"],
        "",
    )
    monkeypatch.setattr(helper_client.os.path, "isfile", lambda p: p == helper_client.PKEXEC)
    got: list = []
    HelperClient().request("status", lambda d, e: got.append(e))
    assert "not installed" in got[0]


REAL = """
import os, sys
sys.path[:0] = [{src!r}, {root!r}]
from types import SimpleNamespace
from bioauth.admin import helper
from tests.fakes import MemoryStore
store = MemoryStore()
deps = helper.Deps(
    env={{"PKEXEC_UID": "1000"}}, geteuid=lambda: 0, getpwuid=lambda u: SimpleNamespace(pw_name="alice"),
    config_path={config!r}, config_uid=os.getuid(), pam_dir={pam!r}, check_entry=lambda e: None,
    build_store=lambda cfg: store, model_id=lambda cfg: "fake-model",
)
sys.exit(helper.serve(deps)[0])
"""


def test_against_the_real_helper(qapp, tmp_path) -> None:
    from tests.test_admin_helper import Env, vectors

    env = Env(tmp_path)
    root = Path(__file__).resolve().parents[1]
    script = tmp_path / "real_helper.py"
    script.write_text(
        REAL.format(src=str(root / "src"), root=str(root), config=str(env.config), pam=str(env.pam))
    )
    client, got = HelperClient([sys.executable, str(script)]), []
    collect(client, "save_samples", got, model_id="fake-model", vectors=vectors(), mode="replace")
    collect(client, "status", got)
    collect(client, "set_service", got, service="gdm-password", enabled=True)
    wait(qapp, lambda: len(got) == 3, 20)
    client.shutdown()
    client.drain()
    assert got[0][1] == {"samples": 8, "batches": [8]}
    assert got[1][1]["enrolled"] and got[2][1] == {"enabled": True, "changed": True}
    assert "bioauth-pam" in (env.pam / "gdm-password").read_text()
    assert json.dumps(got[1][1]) and os.path.exists(env.config)
