import os

import pytest

from bioauth.cli import pam_entry
from bioauth.core import config as config_mod
from bioauth.core.config import Config
from bioauth.core.errors import ConfigError
from bioauth.core.types import AuthResult, Outcome

ENV = {"PAM_USER": "alice", "PAM_SERVICE": "sudo", "PAM_TYPE": "auth"}


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    old = os.umask(0o022)
    yield
    os.umask(old)


class Calls:
    def __init__(self, outcome=Outcome.MATCH, allow=True, load_exc=None, run_exc=None):
        self.outcome, self.allow, self.load_exc, self.run_exc = outcome, allow, load_exc, run_exc
        self.load_args = None
        self.run_called = False
        self.logs = []
        self.alarms = []

    def load(self, *a, **kw):
        self.load_args = (a, kw)
        if self.load_exc:
            raise self.load_exc
        return Config()

    def check(self, ctx, cfg):
        return (True, "ok") if self.allow else (False, "nope")

    def build(self, cfg):
        return []

    def run(self, mods, req, mode):
        self.run_called = True
        if self.run_exc:
            raise self.run_exc
        return AuthResult("face", self.outcome, 0.5)

    def go(self, env=ENV):
        return pam_entry.main(
            [],
            env,
            load=self.load,
            check=self.check,
            build=self.build,
            run=self.run,
            arm=self.alarms.append,
            setup_log=lambda lvl: None,
            log=lambda *a: self.logs.append(a),
        )


def test_match_returns_0():
    c = Calls()
    assert c.go() == 0
    assert c.logs[-1][1] == "allow"


@pytest.mark.parametrize("o", [Outcome.NO_MATCH, Outcome.TIMEOUT, Outcome.UNAVAILABLE, Outcome.ERROR])
def test_other_outcomes_return_1(o):
    assert Calls(outcome=o).go() == 1


def test_policy_deny_skips_orchestrator():
    c = Calls(allow=False)
    assert c.go() == 1
    assert not c.run_called


def test_config_error_returns_1():
    assert Calls(load_exc=ConfigError("bad")).go() == 1


@pytest.mark.parametrize("exc", [RuntimeError("x"), KeyboardInterrupt(), SystemExit(0)])
def test_any_exception_returns_1(exc):
    c = Calls(run_exc=exc)
    assert c.go() == 1
    assert "RuntimeError" in c.logs[-1][1] or c.logs[-1][1].startswith("error:")


def test_path_and_umask_reset():
    Calls().go()
    assert os.environ["PATH"] == "/usr/sbin:/usr/bin:/sbin:/bin"
    cur = os.umask(0)
    os.umask(cur)
    assert cur == 0o077


def test_alarms():
    c = Calls()
    c.go()
    assert c.alarms == [pam_entry.PRE_CONFIG_ALARM, 6]


def test_config_path_not_overridable(monkeypatch):
    monkeypatch.setenv("BIOAUTH_CONFIG", "/tmp/evil.toml")
    c = Calls()
    c.go({**ENV, "BIOAUTH_CONFIG": "/tmp/evil.toml"})
    args, kw = c.load_args
    assert args == (config_mod.DEFAULT_PATH,)
    assert kw == {"require_root_owned": True}
