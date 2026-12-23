"""PolicyGate: decide whether bioauth may even try for this PAM request (LLD section 8)."""

from __future__ import annotations

import json
import pwd
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from bioauth.core.config import PolicyCfg

_RULES = {"allow", "lockscreen_only"}


@dataclass(frozen=True)
class PamContext:
    user: str
    service: str
    pam_type: str
    rhost: str
    tty: str

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> PamContext:
        g = lambda k: env.get(k, "") or ""  # noqa: E731
        return cls(g("PAM_USER"), g("PAM_SERVICE"), g("PAM_TYPE"), g("PAM_RHOST"), g("PAM_TTY"))


_GRAPHICAL_TYPES = {"x11", "wayland", "mir"}
_PROPS = ("Class", "Type", "Remote", "State", "LockedHint")


def _session_props(sid: str, run) -> dict[str, str] | None:  # noqa: ANN001
    """Properties of one session via `loginctl show-session` (None if the call fails)."""
    cmd = ["loginctl", "show-session", sid]
    for prop in _PROPS:
        cmd += ["-p", prop]
    p = run(cmd, capture_output=True, text=True, timeout=2)
    if p.returncode != 0:
        return None
    props: dict[str, str] = {}
    for line in p.stdout.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            props[key.strip()] = value.strip()
    return props


# Newer systemd needs --json for list-sessions: there --output only affects the
# journal and the plain table comes back. Older releases only know --output=json.
_LIST_SESSIONS_CMDS = (
    ["loginctl", "list-sessions", "--json=short", "--no-pager"],
    ["loginctl", "list-sessions", "--output=json", "--no-pager"],
)


def list_sessions(run=subprocess.run) -> list:  # noqa: ANN001
    """Sessions from `loginctl list-sessions` as a JSON list. Raises OSError if no variant works."""
    for cmd in _LIST_SESSIONS_CMDS:
        p = run(cmd, capture_output=True, text=True, timeout=2)
        if p.returncode != 0:
            continue
        try:
            sessions = json.loads(p.stdout)
        except ValueError:
            continue
        if isinstance(sessions, list):
            return sessions
    raise OSError("loginctl list-sessions gave no JSON")


def has_locked_graphical_session(
    user: str,
    uid: int,
    *,
    require_locked: bool = True,
    run=subprocess.run,  # noqa: ANN001
) -> tuple[bool | None, str]:
    """(True, "ok") if `user` has a local graphical session that is locked; else (False, reason).

    A qualifying session has Class "user", a State other than "closing", Type x11/wayland/mir
    (a TTY or unspecified session does not count), Remote "no" and, when `require_locked`,
    LockedHint "yes". Sessions of other users and sessions whose properties cannot be read are
    skipped. Returns (None, "loginctl unavailable") if loginctl fails or prints bad JSON.
    """
    try:
        sessions = list_sessions(run)
        graphical = False
        for s in sessions:
            if not isinstance(s, dict) or s.get("session") is None:
                continue
            if s.get("uid") != uid and s.get("user") != user:
                continue
            props = _session_props(str(s["session"]), run)
            if props is None:
                continue
            if props.get("Class") != "user" or props.get("State") == "closing":
                continue
            if props.get("Type") not in _GRAPHICAL_TYPES or props.get("Remote") != "no":
                continue
            graphical = True
            if not require_locked or props.get("LockedHint") == "yes":
                return True, "ok"
        return False, "session not locked" if graphical else "no graphical session"
    except Exception:
        return None, "loginctl unavailable"


def check(
    ctx: PamContext,
    cfg: PolicyCfg,
    *,
    getpwnam: Callable[[str], pwd.struct_passwd] = pwd.getpwnam,
    has_session: Callable[[str, int], tuple[bool | None, str]] | None = None,
) -> tuple[bool, str]:
    """Return (allowed, reason). Order follows the LLD; first failure wins.

    skip_remote is strict: any non-empty PAM_RHOST denies (even localhost).
    """
    if ctx.pam_type != "auth":
        return False, f"pam_type {ctx.pam_type!r} is not auth"
    if not ctx.user:
        return False, "empty user"
    try:
        pw = getpwnam(ctx.user)
    except Exception:
        return False, "unknown user"
    if pw.pw_uid == 0 and not cfg.allow_root:
        return False, "root not allowed"
    rule = cfg.services.get(ctx.service)
    if rule is None:
        return False, f"service {ctx.service!r} not enabled"
    if cfg.skip_remote and ctx.rhost:
        return False, "remote login"
    if rule not in _RULES:
        return False, f"unknown rule {rule!r}"
    if rule == "lockscreen_only":
        hs = has_session or (
            lambda u, i: has_locked_graphical_session(u, i, require_locked=cfg.require_locked)
        )
        ok, reason = hs(ctx.user, pw.pw_uid)
        if ok is not True:
            return False, f"lockscreen_only: {reason}"
    return True, "ok"
