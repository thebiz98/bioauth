"""Syslog logging for bioauth. Never log embeddings, images or the environment."""

from __future__ import annotations

import logging
import logging.handlers

from bioauth.core.policy import PamContext
from bioauth.core.types import AuthResult

LOGGER_NAME = "bioauth"
_LEVELS = {"debug": logging.DEBUG, "info": logging.INFO, "warning": logging.WARNING, "error": logging.ERROR}


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def setup_logging(level: str = "info", address: str = "/dev/log") -> logging.Logger:
    """Send the `bioauth` logger to syslog; fall back silently to a NullHandler."""
    logger = get_logger()
    for h in list(logger.handlers):
        logger.removeHandler(h)
    logger.setLevel(_LEVELS.get(str(level).lower(), logging.INFO))
    logger.propagate = False
    try:
        handler: logging.Handler = logging.handlers.SysLogHandler(address=address)
        handler.ident = "bioauth: "
        handler.setFormatter(logging.Formatter("%(message)s"))
    except Exception:
        handler = logging.NullHandler()
    logger.addHandler(handler)
    return logger


def _clean(value: str, limit: int = 64) -> str:
    """Make a value safe for a single key=value log line."""
    s = "".join(c if c.isprintable() and not c.isspace() else "_" for c in str(value))
    return s[:limit] or "-"


def _clean_detail(value: str, limit: int = 160) -> str:
    """Like `_clean`, but keeps spaces: the caller quotes it, so nothing may end or escape the quotes."""
    s = "".join(c if c == " " or (c.isprintable() and not c.isspace()) else "_" for c in str(value))
    return s.replace('"', "'").replace("\\", "/")[:limit] or "-"


def format_attempt(ctx: PamContext, decision: str, result: AuthResult | None, ms: int) -> str:
    parts = [f"service={_clean(ctx.service)}", f"user={_clean(ctx.user)}", f"decision={_clean(decision)}"]
    if result is not None:
        parts.append(f"modality={_clean(result.modality)}")
        parts.append(f"outcome={result.outcome.value}")
        if result.score is not None:
            parts.append(f"score={result.score:.2f}")
        if result.detail:
            parts.append(f'detail="{_clean_detail(result.detail)}"')
    parts.append(f"ms={int(ms)}")
    return " ".join(parts)


def log_attempt(ctx: PamContext, decision: str, result: AuthResult | None, ms: int) -> None:
    get_logger().info(format_attempt(ctx, decision, result, ms))


def flush_logging() -> None:
    logging.shutdown()
