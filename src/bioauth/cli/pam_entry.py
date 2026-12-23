"""`bioauth-pam`: the pam_exec entry point. Runs as root; every failure exits non-zero (password fallback)."""

from __future__ import annotations

import os
import signal
import sys
import time
from collections.abc import Callable, Mapping
from typing import Any

from bioauth.core import orchestrator, policy
from bioauth.core.config import DEFAULT_PATH, load_config
from bioauth.core.policy import PamContext
from bioauth.core.registry import build_modalities
from bioauth.core.types import AuthRequest, AuthResult, Outcome

SAFE_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
PRE_CONFIG_ALARM = 15


def _hard_exit(signum, frame) -> None:  # noqa: ANN001, ARG001
    os._exit(1)


def _arm(seconds: int) -> None:
    """Install the SIGALRM backstop and (re)start the alarm."""
    signal.signal(signal.SIGALRM, _hard_exit)
    signal.alarm(seconds)


def main(
    argv: list[str] | None = None,  # noqa: ARG001 - pam_exec passes no arguments we use
    env: Mapping[str, str] | None = None,
    *,
    load: Callable[..., Any] = load_config,
    check: Callable[..., tuple[bool, str]] = policy.check,
    build: Callable[[Any], list[Any]] = build_modalities,
    run: Callable[..., AuthResult] = orchestrator.run,
    arm: Callable[[int], None] = _arm,
    setup_log: Callable[[str], Any] | None = None,
    log: Callable[..., None] | None = None,
) -> int:
    """Return 0 only on MATCH, 1 otherwise. Never raises."""
    from bioauth.cli import logsetup

    setup_log = setup_log or logsetup.setup_logging
    log = log or logsetup.log_attempt
    start = time.monotonic()
    ctx = PamContext("", "", "", "", "")
    try:
        os.environ["PATH"] = SAFE_PATH
        os.environ["OPENCV_LOG_LEVEL"] = "ERROR"  # read when cv2 is first imported, in build()
        os.umask(0o077)
        arm(PRE_CONFIG_ALARM)
        ctx = PamContext.from_env(env if env is not None else os.environ)
        try:
            setup_log("info")
        except Exception:  # noqa: S110
            pass
        # Fixed path, root-owned check, no override through env or arguments.
        cfg = load(DEFAULT_PATH, require_root_owned=True)
        try:
            setup_log(cfg.general.log_level)
        except Exception:  # noqa: S110
            pass
        arm(int(cfg.general.timeout_seconds) + 2)

        ok, reason = check(ctx, cfg.policy)
        if not ok:
            log(ctx, f"deny:{reason}", None, _ms(start))
            return 1
        req = AuthRequest(ctx.user, ctx.service, time.monotonic() + cfg.general.timeout_seconds)
        result = run(build(cfg), req, cfg.policy.mode)
        log(ctx, "allow", result, _ms(start))
        return 0 if result.outcome is Outcome.MATCH else 1
    except BaseException as e:
        try:
            log(ctx, f"error:{type(e).__name__}", None, _ms(start))
        except BaseException:  # noqa: S110
            pass
        return 1


def _ms(start: float) -> int:
    return int((time.monotonic() - start) * 1000)


def entry() -> None:
    """Console-script entry. os._exit avoids joining non-daemon worker threads at interpreter exit."""
    code = 1
    try:
        code = main()
    except BaseException:
        code = 1
    try:
        from bioauth.cli import logsetup

        logsetup.flush_logging()
        sys.stdout.flush()
        sys.stderr.flush()
    except BaseException:  # noqa: S110
        pass
    os._exit(code)


if __name__ == "__main__":
    entry()
