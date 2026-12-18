"""PolicyGate: decide whether bioauth may even try for this PAM request (LLD section 8)."""

from __future__ import annotations

import json
import os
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


def _session_class(sid: str, run) -> str | None:  # noqa: ANN001
    """Class of one session via `loginctl show-session` (systemd < 256 omits it from list-sessions)."""
    p = run(
        ["loginctl", "show-session", sid, "-p", "Class", "--value"],
        capture_output=True,
        text=True,
        timeout=2,
    )
    return p.stdout.strip() if p.returncode == 0 else None


def has_user_session(user: str, uid: int, *, run=subprocess.run, exists=os.path.exists) -> bool | None:  # noqa: ANN001
    """True/False if a live "user"-class session exists for `user`; None if it cannot be determined.

    Uses `loginctl list-sessions --output=json`. Older systemd (< 256) leaves out the "class" field,
    so for such entries the class is read with `loginctl show-session <id> -p Class`. Greeter
    sessions (class "greeter", e.g. user gdm), sessions of other users and sessions in state
    "closing" (just logged out) do not count. If loginctl fails or prints bad JSON, falls back to
    /run/systemd/users/<uid>.
    """
    try:
        p = run(
            ["loginctl", "list-sessions", "--output=json", "--no-pager"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if p.returncode == 0:
            sessions = json.loads(p.stdout)
            if isinstance(sessions, list):
                for s in sessions:
                    if not isinstance(s, dict):
                        continue
                    if s.get("uid") != uid and s.get("user") != user:
                        continue
                    if s.get("state") == "closing":
                        continue
                    cls = s.get("class")
                    if cls is None and s.get("session") is not None:
                        cls = _session_class(str(s["session"]), run)
                    if cls == "user":
                        return True
                return False
    except Exception:  # noqa: S110
        pass
    try:
        if exists(f"/run/systemd/users/{uid}"):
            return True
    except Exception:  # noqa: S110
        pass
    return None


def check(
    ctx: PamContext,
    cfg: PolicyCfg,
    *,
    getpwnam: Callable[[str], pwd.struct_passwd] = pwd.getpwnam,
    has_session: Callable[[str, int], bool | None] | None = None,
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
        hs = has_session or has_user_session
        if hs(ctx.user, pw.pw_uid) is not True:
            return False, "lockscreen_only: no existing session"
    return True, "ok"
