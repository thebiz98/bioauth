"""Run modalities concurrently and combine their results (LLD section 7).

Threads and PAM: worker threads are non-daemon (ThreadPoolExecutor), but run() never joins them
(`shutdown(wait=False)`), so a modality that ignores `cancel` cannot delay the return of run().
The PAM entry's hard alarm / os._exit remains the last line of defence for such stragglers.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FutureTimeout
from time import monotonic

from bioauth.core.interfaces import Modality
from bioauth.core.types import AuthRequest, AuthResult, Outcome

ORCH = "orchestrator"
# Extra time past the deadline so a modality can return its own TIMEOUT (with diagnostics).
GRACE_SECONDS = 0.5


def _safe(call, default: bool = False) -> bool:  # noqa: ANN001
    try:
        return bool(call())
    except Exception:
        return default


def _call(m: Modality, req: AuthRequest, cancel: threading.Event) -> AuthResult:
    """Wrap authenticate so a contract violation becomes ERROR, never MATCH."""
    try:
        r = m.authenticate(req, cancel)
    except Exception as e:
        return AuthResult(m.name, Outcome.ERROR, detail=f"{type(e).__name__}")
    if not isinstance(r, AuthResult):
        return AuthResult(m.name, Outcome.ERROR, detail="bad result type")
    return r


def run(modalities: list[Modality], req: AuthRequest, mode: str) -> AuthResult:
    """Combine modality results.

    - "any": first MATCH wins. If none matched: NO_MATCH, except UNAVAILABLE when every
      result was UNAVAILABLE/ERROR/CANCELLED-free of any NO_MATCH (nothing could actually judge).
    - "all": first non-MATCH is returned; if all match, MATCH from "orchestrator" with the min score.
    - A single modality's result is passed through unchanged (keeps its score and detail).
    - Deadline plus a short grace passes -> TIMEOUT. Unknown mode -> ERROR.
    """
    if mode not in ("any", "all"):
        return AuthResult(ORCH, Outcome.ERROR, detail=f"unknown mode {mode!r}")
    avail = []
    for m in modalities:
        try:
            ok = bool(m.is_available()) and bool(m.is_enrolled(req.user))
        except Exception:
            ok = False
        if ok:
            avail.append(m)
    if not avail:
        return AuthResult(ORCH, Outcome.UNAVAILABLE, detail="no available enrolled modality")

    cancel = threading.Event()
    ex = ThreadPoolExecutor(max_workers=len(avail))
    results: list[AuthResult] = []
    try:
        futs = [ex.submit(_call, m, req, cancel) for m in avail]
        try:
            for f in as_completed(futs, timeout=max(0.0, req.deadline - monotonic()) + GRACE_SECONDS):
                try:
                    r = f.result()
                except Exception as e:
                    r = AuthResult(ORCH, Outcome.ERROR, detail=type(e).__name__)
                results.append(r)
                if mode == "any" and r.outcome is Outcome.MATCH:
                    cancel.set()
                    return r
                if mode == "all" and r.outcome is not Outcome.MATCH:
                    cancel.set()
                    return r
        except FutureTimeout:
            cancel.set()
            return AuthResult(ORCH, Outcome.TIMEOUT, detail="deadline reached")
        cancel.set()
        if mode == "all":
            scores = [r.score for r in results if r.score is not None]
            return AuthResult(ORCH, Outcome.MATCH, score=min(scores) if scores else None)
        if results and all(r.outcome is Outcome.UNAVAILABLE for r in results):
            return AuthResult(ORCH, Outcome.UNAVAILABLE, detail="all modalities unavailable")
        if len(avail) == 1 and len(results) == 1:
            return results[0]  # keep the modality's own outcome, score and detail
        return AuthResult(ORCH, Outcome.NO_MATCH)
    finally:
        cancel.set()
        ex.shutdown(wait=False, cancel_futures=True)
