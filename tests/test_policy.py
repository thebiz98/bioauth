import json
from types import SimpleNamespace

from bioauth.core.config import PolicyCfg
from bioauth.core.policy import PamContext, check, has_user_session

USERS = {"alice": 1000, "bob": 1001, "root": 0}


def getpwnam(name):
    if name not in USERS:
        raise KeyError(name)
    return SimpleNamespace(pw_uid=USERS[name], pw_name=name)


def ctx(**kw):
    d = dict(user="alice", service="sudo", pam_type="auth", rhost="", tty="")
    d.update(kw)
    return PamContext(**d)


def cfg(**kw):
    d = dict(services={"sudo": "allow"})
    d.update(kw)
    return PolicyCfg(**d)


def chk(c, p, hs=None):
    return check(c, p, getpwnam=getpwnam, has_session=hs)


def test_allow():
    assert chk(ctx(), cfg()) == (True, "ok")


def test_wrong_pam_type():
    assert not chk(ctx(pam_type="account"), cfg())[0]


def test_empty_and_unknown_user():
    assert not chk(ctx(user=""), cfg())[0]
    assert not chk(ctx(user="nobody_here"), cfg())[0]


def test_root():
    p = cfg(services={"sudo": "allow"})
    assert not chk(ctx(user="root"), p)[0]
    assert chk(ctx(user="root"), cfg(allow_root=True))[0]


def test_service_not_listed():
    assert not chk(ctx(service="sshd"), cfg())[0]


def test_remote():
    assert not chk(ctx(rhost="10.0.0.1"), cfg())[0]
    assert not chk(ctx(rhost="localhost"), cfg())[0]
    assert chk(ctx(rhost="10.0.0.1"), cfg(skip_remote=False))[0]


def test_unknown_rule():
    assert not chk(ctx(), cfg(services={"sudo": "weird"}))[0]


def lock_cfg():
    return cfg(services={"sudo": "lockscreen_only"})


def test_lockscreen_hook():
    assert chk(ctx(), lock_cfg(), lambda u, uid: True)[0]
    assert not chk(ctx(), lock_cfg(), lambda u, uid: False)[0]
    ok, why = chk(ctx(), lock_cfg(), lambda u, uid: None)
    assert not ok and "no existing session" in why


def fake_run(sessions=None, rc=0, raw=None, raises=False, classes=None):
    """Fake loginctl. `classes` maps session id -> Class for `show-session` (systemd < 256)."""

    def run(cmd, **kw):
        assert cmd[0] == "loginctl"
        if raises:
            raise FileNotFoundError
        if cmd[1] == "show-session":
            cls = (classes or {}).get(cmd[2])
            return SimpleNamespace(returncode=0 if cls else 1, stdout=f"{cls or ''}\n")
        out = raw if raw is not None else json.dumps(sessions)
        return SimpleNamespace(returncode=rc, stdout=out)

    return run


def no(_):
    return False


def yes(_):
    return True


def test_session_own_user():
    s = [{"user": "alice", "uid": 1000, "class": "user"}]
    assert has_user_session("alice", 1000, run=fake_run(s), exists=no) is True


def test_session_greeter_only():
    s = [{"user": "gdm", "uid": 120, "class": "greeter"}, {"user": "alice", "uid": 1000, "class": "greeter"}]
    assert has_user_session("alice", 1000, run=fake_run(s), exists=no) is False


def test_session_other_user():
    s = [{"user": "bob", "uid": 1001, "class": "user"}]
    assert has_user_session("alice", 1000, run=fake_run(s), exists=no) is False


def test_session_missing_class_and_unknown():
    s = [{"user": "alice", "uid": 1000}]
    assert has_user_session("alice", 1000, run=fake_run(s), exists=no) is False


def test_session_class_from_show_session():
    # systemd < 256: list-sessions has no "class"; it is read per session.
    s = [{"session": "2", "user": "alice", "uid": 1000, "state": "active"}]
    assert has_user_session("alice", 1000, run=fake_run(s, classes={"2": "user"}), exists=no) is True
    g = [{"session": "c1", "user": "alice", "uid": 1000}]
    assert has_user_session("alice", 1000, run=fake_run(g, classes={"c1": "greeter"}), exists=no) is False


def test_session_closing_does_not_count():
    s = [{"session": "3", "user": "alice", "uid": 1000, "class": "user", "state": "closing"}]
    assert has_user_session("alice", 1000, run=fake_run(s), exists=no) is False


def test_loginctl_failure_fallback():
    assert has_user_session("alice", 1000, run=fake_run(rc=1, raw=""), exists=yes) is True
    assert has_user_session("alice", 1000, run=fake_run(raises=True), exists=yes) is True
    assert has_user_session("alice", 1000, run=fake_run(raw="not json"), exists=yes) is True


def test_both_fail():
    assert has_user_session("alice", 1000, run=fake_run(raises=True), exists=no) is None
    assert has_user_session("alice", 1000, run=fake_run(raw="{"), exists=no) is None


def test_from_env():
    c = PamContext.from_env(
        {"PAM_USER": "alice", "PAM_SERVICE": "sudo", "PAM_TYPE": "auth", "PAM_TTY": "/dev/tty1"}
    )
    assert c == PamContext("alice", "sudo", "auth", "", "/dev/tty1")
    assert PamContext.from_env({}) == PamContext("", "", "", "", "")
