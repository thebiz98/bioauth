"""`bioauth gui-helper`: the root side of the window, started by pkexec (LLD 13).

It takes a fixed list of commands on stdin from an unprivileged process, so every request is hostile until
checked. The user is the one who ran pkexec and the config is the root-owned default; nothing else is chosen
by the caller."""

from __future__ import annotations

import base64
import dataclasses
import math
import os
import pwd
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from bioauth.admin import config_edit, protocol
from bioauth.cli import doctor, logsetup, pam_config
from bioauth.core import registry
from bioauth.core.config import DEFAULT_PATH, Config, FingerprintCfg
from bioauth.core.errors import BioauthError
from bioauth.core.types import AuthRequest, FaceBox, Frame, Outcome
from bioauth.face import samples
from bioauth.storage.file_store import validate_user

SAFE_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
IDLE_SECONDS = 300.0
STOP_SECONDS = 3.0  # how long a cancelled test may take to stop
OVERRUN_SECONDS = 10.0  # how far past its timeout a test may run (camera start and release)
TICK = 0.05
FRAME_INTERVAL = 0.1
FRAME_WIDTH = 320
FRAME_HEIGHT = 480
_UID_RE = re.compile(r"[0-9]{1,10}")


class HelperError(BioauthError):
    """A request the helper refuses; the message is shown to the user."""


def build_face_modality(cfg: Config) -> Any:
    """The face modality exactly as PAM would build it, without the policy gate."""
    only_face = dataclasses.replace(cfg, fingerprint=FingerprintCfg(False))
    return registry.build_modalities(only_face)[0]


def expected_model_id(cfg: Config) -> str:
    """The configured embedder's model id, without loading its network when the class declares it."""
    declared = getattr(registry.resolve("embedder", cfg.face.embedder.type), "model_id", None)
    if isinstance(declared, str):
        return declared
    return registry.build("embedder", cfg.face.embedder).model_id


def build_store(cfg: Config) -> Any:
    return registry.build("store", cfg.face.store)


@dataclass
class Deps:
    """Everything the helper touches outside itself, so tests need no root, camera or models."""

    env: Mapping[str, str] = field(default_factory=lambda: os.environ)
    geteuid: Callable[[], int] = os.geteuid
    getpwuid: Callable[[int], Any] = pwd.getpwuid
    stdin_fd: int = 0
    stdout_fd: int = 1
    config_path: str = DEFAULT_PATH
    config_uid: int = 0
    by_id_dir: str = doctor.BY_ID_DIR
    pam_dir: str = pam_config.PAM_DIR
    pam_entry: str = pam_config.DEFAULT_ENTRY
    check_entry: Callable[[str], None] = pam_config.check_entry_default
    build_store: Callable[[Config], Any] = build_store
    build_modality: Callable[[Config], Any] = build_face_modality
    model_id: Callable[[Config], str] = expected_model_id
    clock: Callable[[], float] = time.monotonic
    idle_seconds: float = IDLE_SECONDS
    stop_seconds: float = STOP_SECONDS
    overrun_seconds: float = OVERRUN_SECONDS


def caller(deps: Deps) -> str:
    """The user who started the helper through pkexec. No other source is accepted."""
    if deps.geteuid() != 0:
        raise HelperError("the helper must run as root, started through pkexec")
    raw = deps.env.get("PKEXEC_UID", "")
    if not _UID_RE.fullmatch(raw):
        raise HelperError("the helper must be started through pkexec")
    uid = int(raw)
    if uid == 0:
        raise HelperError("face unlock for root is not managed here")
    try:
        name = deps.getpwuid(uid).pw_name
    except (KeyError, OverflowError) as e:
        raise HelperError("the calling user does not exist") from e
    return validate_user(name)


def _refuse_polkit(cfg: Config) -> None:
    """If a face can approve a polkit prompt, a face could approve changes to face unlock.

    `lockscreen_only` is no protection here: a program in the session can set LockedHint itself."""
    if "polkit-1" in cfg.policy.services:
        raise HelperError(
            "the config lets a face approve administrator prompts (polkit-1); remove that rule first"
        )


def _clean_error(e: BaseException) -> str:
    return str(e) if isinstance(e, BioauthError) else f"internal error ({type(e).__name__})"


def _log(user: str, action: str, result: str) -> None:
    """One line per change. Never vectors, frames or config values."""
    c = logsetup._clean
    logsetup.get_logger().info(f"gui-helper user={c(user)} action={c(action)} result={c(result)}")


def _finite(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def encode_view(frame: Frame, faces: list[FaceBox], info: dict) -> dict[str, Any]:
    """A `frame` event: a small JPEG and the boxes in its coordinates."""
    import cv2

    h, w = frame.shape[:2]
    scale = min(1.0, FRAME_WIDTH / w, FRAME_HEIGHT / h)
    if scale < 1.0:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if not ok:
        raise ValueError("cannot encode frame")
    boxes = [
        [round(f.x * scale), round(f.y * scale), round(f.w * scale), round(f.h * scale), _finite(f.score)]
        for f in faces
    ]
    return {
        "jpeg": base64.b64encode(jpeg.tobytes()).decode("ascii"),
        "w": frame.shape[1],
        "h": frame.shape[0],
        "boxes": boxes,
        "gate": info.get("gate"),
        "score": _finite(info.get("score")),
        "liveness": _finite(info.get("liveness")),
    }


class _Trial:
    """One `test_unlock` run in a worker thread. The worker sends its own frames and answer."""

    def __init__(self, deps: Deps, cfg: Config, user: str, rid: int, out: protocol.Writer):
        self.deps, self.cfg, self.user, self.rid, self.out = deps, cfg, user, rid, out
        self.cancel = threading.Event()
        self.finished = threading.Event()
        self.cancelled_at: float | None = None
        self.give_up_at = deps.clock() + cfg.general.timeout_seconds + deps.overrun_seconds
        self._claim = threading.Lock()  # exactly one final answer: the worker's or the watchdog's
        self._next_frame = 0.0
        self.thread = threading.Thread(target=self._run, name="test-unlock", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        if self.cancelled_at is None:
            self.cancelled_at = self.deps.clock()
        self.cancel.set()

    def stuck(self) -> bool:
        now = self.deps.clock()
        late = self.cancelled_at is not None and now - self.cancelled_at >= self.deps.stop_seconds
        return not self.finished.is_set() and (late or now >= self.give_up_at)

    def answer(self, message: dict[str, Any]) -> None:
        if self._claim.acquire(blocking=False):
            self.finished.set()  # before sending, so the next request is not told "busy"
            self.out.send({"id": self.rid, **message})

    def _view(self, frame: Frame, faces: list[FaceBox], info: dict) -> None:
        now = time.monotonic()
        early = now < self._next_frame and info.get("liveness") is None  # always show a liveness score
        if early or self.cancel.is_set() or self.finished.is_set():
            return
        self._next_frame = now + FRAME_INTERVAL
        event = {"id": self.rid, "event": "frame", "data": encode_view(frame, faces, info)}
        self.out.send(event, droppable=True)

    def _run(self) -> None:
        try:
            modality = self.deps.build_modality(self.cfg)
            modality.on_view = self._view
            start = time.monotonic()
            req = AuthRequest(self.user, "test", start + self.cfg.general.timeout_seconds)
            r = modality.authenticate(req, self.cancel)
            data = {
                "outcome": r.outcome.value,
                "score": _finite(r.score),
                "detail": r.detail[:500],
                "ms": int((time.monotonic() - start) * 1000),
                "matched": r.outcome is Outcome.MATCH,
            }
            _log(self.user, "test_unlock", r.outcome.value)
            self.answer({"ok": True, "data": data})
        except BaseException as e:
            _log(self.user, "test_unlock", f"error:{type(e).__name__}")
            self.answer({"ok": False, "error": _clean_error(e)})


# Argument names and exact JSON types of each command.
_SCHEMAS: dict[str, dict[str, type]] = {
    "status": {},
    "save_samples": {"model_id": str, "vectors": list, "mode": str},
    "remove_samples": {},
    "save_config": {"changes": dict, "base_sha256": str},
    "test_unlock": {},
    "cancel": {},
    "set_service": {"service": str, "enabled": bool},
}
_CHANGES = {"save_samples", "remove_samples", "save_config", "set_service"}


class Helper:
    """The command handlers for one user and one pipe."""

    def __init__(self, deps: Deps, user: str, out: protocol.Writer):
        self.deps = deps
        self.user = user
        self.out = out
        self.trial: _Trial | None = None
        self.stuck = False  # a test thread that will not stop: the process must be killed

    # ------------------------------------------------------------ config

    def load_config(self) -> tuple[Config | None, str]:
        """The config as it is now, or why it can't be used. Raises for a polkit rule."""
        try:
            cfg = config_edit.load_checked(self.deps.config_path, self.deps.config_uid)
        except Exception as e:  # parse_config can also raise TypeError on odd values
            return None, _clean_error(e)
        _refuse_polkit(cfg)
        return cfg, ""

    def _need_config(self) -> Config:
        cfg, problem = self.load_config()
        if cfg is None:
            raise HelperError(f"the config file is missing or invalid: {problem}")
        return cfg

    def _store(self, cfg: Config) -> Any:
        return self.deps.build_store(cfg)

    # ------------------------------------------------------------ dispatch

    def handle(self, rid: int, cmd: str, args: dict[str, Any]) -> None:
        action = cmd
        try:
            schema = _SCHEMAS.get(cmd)
            if schema is None:
                raise HelperError("unknown command")
            if args.keys() != schema.keys() or any(type(args[k]) is not t for k, t in schema.items()):
                raise HelperError(f"wrong arguments for {cmd}")
            if cmd == "set_service":
                action = f"{'enable' if args['enabled'] else 'disable'}_service:{args['service']}"
            if cmd == "cancel":
                self.out.send({"id": rid, "ok": True, "data": {"cancelled": self._cancel()}})
                return
            if self.running():
                raise HelperError("busy: a test is running")
            if cmd == "test_unlock":
                self._test_unlock(rid)
                return
            data = getattr(self, f"_{cmd}")(**args)
            if cmd in _CHANGES:
                _log(self.user, action, "ok")
            self.out.send({"id": rid, "ok": True, "data": data})
        except Exception as e:
            if cmd in _CHANGES or not isinstance(e, BioauthError):
                _log(self.user, action if cmd in _SCHEMAS else "unknown", f"error:{type(e).__name__}")
            self.out.send({"id": rid, "ok": False, "error": _clean_error(e)[:2000]})

    def running(self) -> bool:
        return self.trial is not None and not self.trial.finished.is_set()

    def _cancel(self) -> bool:
        if not self.running():
            return False
        self.trial.stop()
        return True

    # ------------------------------------------------------------ commands

    def _status(self) -> dict[str, Any]:
        cfg, problem = self.load_config()
        data: dict[str, Any] = {
            "enrolled": False,
            "samples": 0,
            "batches": [],
            "created": None,
            "model_ok": False,
            "services": self._services(cfg),
            "config_error": problem,
            "store_error": "",
        }
        if cfg is None:
            return data
        try:
            tpl = self._store(cfg).load(self.user)
            if tpl is not None:
                data.update(
                    enrolled=True,
                    samples=len(tpl.embeddings),
                    batches=list(tpl.batches),
                    created=tpl.created.isoformat(),
                )
                data["model_ok"] = tpl.model_id == self.deps.model_id(cfg)
        except BioauthError as e:
            data["store_error"] = str(e)
        return data

    def _services(self, cfg: Config | None) -> dict[str, dict[str, Any]]:
        rules = cfg.policy.services if cfg is not None else {}
        names = sorted({*doctor.find_display_managers(self.deps.pam_dir), *rules})
        out = {}
        for name in names[:64]:
            try:
                enabled = pam_config.status(name, pam_dir=self.deps.pam_dir)
            except (BioauthError, OSError):
                enabled = False
            out[name] = {"rule": rules.get(name), "enabled": enabled}
        return out

    def _save_samples(self, model_id: str, vectors: list, mode: str) -> dict[str, Any]:
        if mode not in ("replace", "add"):
            raise HelperError("mode must be replace or add")
        cfg = self._need_config()
        store = self._store(cfg)
        expected = self.deps.model_id(cfg)
        existing = store.load(self.user) if mode == "add" else None
        batch = samples.check_batch(vectors, model_id, expected, existing)
        tpl = samples.merge(existing, batch, user=self.user, model_id=expected, now=datetime.now(UTC))
        store.save(tpl)
        return {"samples": len(tpl.embeddings), "batches": list(tpl.batches)}

    def _remove_samples(self) -> dict[str, Any]:
        # Needs the config: guessing the store could report success with the samples still there.
        self._store(self._need_config()).delete(self.user)
        return {}

    def _save_config(self, changes: dict, base_sha256: str) -> dict[str, Any]:
        self._need_config()
        sha = config_edit.apply_changes(
            self.deps.config_path,
            changes,
            base_sha256,
            expected_uid=self.deps.config_uid,
            by_id_dir=self.deps.by_id_dir,
        )
        return {"sha256": sha}

    def _test_unlock(self, rid: int) -> None:
        cfg = self._need_config()
        if not cfg.face.enabled:
            raise HelperError("face unlock is turned off in the config")
        self.trial = _Trial(self.deps, cfg, self.user, rid, self.out)

    def _set_service(self, service: str, enabled: bool) -> dict[str, Any]:
        if service not in doctor.DISPLAY_MANAGERS:
            raise HelperError("only display manager services can be changed here")
        if not enabled:  # turning it off never depends on the config
            changed = pam_config.disable(service, pam_dir=self.deps.pam_dir)
            return {"enabled": False, "changed": changed}
        cfg = self._need_config()
        if cfg.policy.services.get(service) != "lockscreen_only":
            raise HelperError(f'the config needs {service} = "lockscreen_only" under [policy.services]')
        if not cfg.face.enabled:
            raise HelperError("face unlock is turned off in the config")
        tpl = self._store(cfg).load(self.user)
        if tpl is None or not tpl.embeddings:
            raise HelperError("enroll your face first")
        if tpl.model_id != self.deps.model_id(cfg):
            raise HelperError("your samples use a different face model; enroll again")
        changed = pam_config.enable(
            service, pam_dir=self.deps.pam_dir, entry=self.deps.pam_entry, check_entry=self.deps.check_entry
        )
        return {"enabled": True, "changed": changed}

    # ------------------------------------------------------------ loop

    def serve(self, reader: protocol.LineReader) -> int:
        """Answer requests until end of input, a bad request, the idle limit or a stuck test."""
        clock = self.deps.clock
        last = clock()
        testing = False
        try:
            while not self.out.broken:
                if testing and not self.running():
                    testing, last = False, clock()  # the idle limit starts again after a test
                if testing and self.trial.stuck():
                    self.trial.answer({"ok": False, "error": "the camera did not respond"})
                    self.stuck = True
                    return 1
                idle_left = self.deps.idle_seconds - (clock() - last)
                if not testing and idle_left <= 0:
                    return 0
                try:
                    line = reader.read_line(TICK if testing else min(idle_left, 1.0))
                except protocol.EndOfInput:
                    return 0
                except protocol.ProtocolError as e:
                    self.out.send({"id": None, "ok": False, "error": str(e)})
                    return 1
                if line is None:
                    continue
                try:
                    request = protocol.parse_request(line)
                except protocol.ProtocolError as e:
                    self.out.send({"id": None, "ok": False, "error": str(e)})
                    return 1
                last = clock()
                self.handle(*request)
                testing = testing or self.running()
            return 0
        finally:
            self.close()

    def close(self) -> None:
        """Cancel a running test and wait a little for it."""
        if self.trial is None:
            return
        self.trial.stop()
        self.trial.thread.join(self.deps.stop_seconds)
        if self.trial.thread.is_alive():
            self.stuck = True


def serve(deps: Deps) -> tuple[int, bool]:
    """Run one session. Returns (exit code, whether a thread is stuck and the process must be killed)."""
    out = protocol.Writer(deps.stdout_fd)
    try:
        user = caller(deps)
        helper = Helper(deps, user, out)
        helper.load_config()  # raises for a polkit rule
    except Exception as e:
        _log("-", "start", f"refused:{type(e).__name__}")
        out.send({"id": 0, "ok": False, "error": _clean_error(e)})
        return 1, False
    out.send({"id": 0, "event": "ready", "data": {"protocol": protocol.PROTOCOL}})
    code = helper.serve(protocol.LineReader(deps.stdin_fd))
    return code, helper.stuck


def run() -> int:
    """Process entry for `bioauth gui-helper`: harden the process, then serve on the real stdin/stdout."""
    code, stuck = 1, False
    try:
        # Keep the protocol pipe on a private fd; anything else that writes to stdout goes to stderr.
        sys.stdout.flush()
        out_fd = os.dup(1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        os.environ["PATH"] = SAFE_PATH
        os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
        os.environ.pop("BIOAUTH_CONFIG", None)
        os.umask(0o077)
        logsetup.setup_logging("info")
        code, stuck = serve(Deps(stdout_fd=out_fd))
    except BaseException as e:
        _log("-", "run", f"error:{type(e).__name__}")
    if stuck:
        try:
            logsetup.flush_logging()
            sys.stderr.flush()
        finally:
            os._exit(1)
    return code
