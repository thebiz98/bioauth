import json
from types import SimpleNamespace

from bioauth.core.config import PolicyCfg
from bioauth.core.policy import PamContext, check, has_locked_graphical_session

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
    assert chk(ctx(), lock_cfg(), lambda u, uid: (True, "ok"))[0]
    ok, why = chk(ctx(), lock_cfg(), lambda u, uid: (False, "session not locked"))
    assert not ok and why == "lockscreen_only: session not locked"
    ok, why = chk(ctx(), lock_cfg(), lambda u, uid: (None, "loginctl unavailable"))
    assert not ok and "loginctl unavailable" in why


GOOD = {"Class": "user", "Type": "wayland", "Remote": "no", "State": "active", "LockedHint": "yes"}


def fake_run(sessions=None, props=None, rc=0, raw=None, raises=False):
    """Fake loginctl. `props` maps session id -> show-session properties (missing id = failure)."""

    def run(cmd, **kw):
        assert cmd[0] == "loginctl"
        if raises:
            raise FileNotFoundError
        if cmd[1] == "show-session":
            pr = (props or {}).get(cmd[2])
            if pr is None:
                return SimpleNamespace(returncode=1, stdout="")
            return SimpleNamespace(returncode=0, stdout="".join(f"{k}={v}\n" for k, v in pr.items()))
        out = raw if raw is not None else json.dumps(sessions)
        return SimpleNamespace(returncode=rc, stdout=out)

    return run


def entry(sid="2", user="alice", uid=1000):
    return {"session": sid, "user": user, "uid": uid}


def has(sessions, props, **kw):
    return has_locked_graphical_session("alice", 1000, run=fake_run(sessions, props), **kw)


def test_locked_graphical_allows():
    assert has([entry()], {"2": GOOD}) == (True, "ok")


def test_tty_only_denies():
    r = has([entry()], {"2": {**GOOD, "Type": "tty", "LockedHint": "no"}})
    assert r == (False, "no graphical session")
    assert not chk(ctx(), lock_cfg(), lambda u, i: r)[0]
    assert has([entry()], {"2": {**GOOD, "Type": "unspecified"}}) == (False, "no graphical session")


def test_unlocked_denies():
    r = has([entry()], {"2": {**GOOD, "LockedHint": "no"}})
    assert r == (False, "session not locked")
    ok, why = chk(ctx(), lock_cfg(), lambda u, i: r)
    assert not ok and why == "lockscreen_only: session not locked"


def test_remote_denies():
    assert has([entry()], {"2": {**GOOD, "Remote": "yes"}}) == (False, "no graphical session")


def test_closing_denies():
    assert has([entry()], {"2": {**GOOD, "State": "closing"}})[0] is False


def test_greeter_denies():
    assert has([entry()], {"2": {**GOOD, "Class": "greeter"}})[0] is False


def test_other_user_denies():
    assert has([entry(user="bob", uid=1001)], {"2": GOOD}) == (False, "no graphical session")


def test_loginctl_failure_is_unknown():
    for run in (fake_run(rc=1, raw=""), fake_run(raises=True), fake_run(raw="not json"), fake_run(raw="{}")):
        r = has_locked_graphical_session("alice", 1000, run=run)
        assert r == (None, "loginctl unavailable")
        assert not chk(ctx(), lock_cfg(), lambda u, i, r=r: r)[0]


def test_require_locked_false():
    unlocked = {"2": {**GOOD, "LockedHint": "no"}}
    assert has([entry()], unlocked, require_locked=False) == (True, "ok")
    tty = {"2": {**GOOD, "Type": "tty", "LockedHint": "no"}}
    assert has([entry()], tty, require_locked=False) == (False, "no graphical session")


def test_check_uses_cfg_require_locked(monkeypatch):
    import bioauth.core.policy as pol

    seen = {}

    def fake(user, uid, *, require_locked=True, run=None):
        seen["rl"] = require_locked
        return True, "ok"

    monkeypatch.setattr(pol, "has_locked_graphical_session", fake)
    assert chk(ctx(), cfg(services={"sudo": "lockscreen_only"}, require_locked=False))[0]
    assert seen["rl"] is False


def test_failing_show_session_skipped():
    sessions = [entry("1"), entry("2")]
    assert has(sessions, {"2": GOOD}) == (True, "ok")  # "1" has no props -> show-session fails


def test_from_env():
    c = PamContext.from_env(
        {"PAM_USER": "alice", "PAM_SERVICE": "sudo", "PAM_TYPE": "auth", "PAM_TTY": "/dev/tty1"}
    )
    assert c == PamContext("alice", "sudo", "auth", "", "/dev/tty1")
    assert PamContext.from_env({}) == PamContext("", "", "", "", "")


def versioned_run(new_systemd):
    """Fake loginctl that understands only one JSON flag, like real systemd releases."""
    table = "SESSION  UID USER  SEAT  CLASS\n      2 1000 alice seat0 user\n"
    rows = json.dumps([entry()])

    def run(cmd, **kw):
        if cmd[1] == "show-session":
            return SimpleNamespace(returncode=0, stdout="".join(f"{k}={v}\n" for k, v in GOOD.items()))
        if "--json=short" in cmd:
            return SimpleNamespace(returncode=0 if new_systemd else 1, stdout=rows if new_systemd else "")
        # --output=json: newer systemd ignores it for list-sessions and prints the table.
        return SimpleNamespace(returncode=0, stdout=table if new_systemd else rows)

    return run


def test_list_sessions_new_and_old_systemd():
    for new in (True, False):
        assert has_locked_graphical_session("alice", 1000, run=versioned_run(new)) == (True, "ok")
