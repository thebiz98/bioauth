"""`bioauth` command line (LLD section 12)."""

from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from bioauth.cli import doctor, pam_config
from bioauth.core import orchestrator, policy, registry
from bioauth.core.config import DEFAULT_PATH, Config, load_config
from bioauth.core.errors import BioauthError
from bioauth.core.policy import PamContext
from bioauth.core.types import AuthRequest, Outcome
from bioauth.storage.file_store import validate_user

EXIT_OK, EXIT_FAIL, EXIT_ERROR = 0, 1, 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bioauth", description="Face and fingerprint unlock for Linux")
    p.add_argument("--config", help="config file (default: BIOAUTH_CONFIG or /etc/bioauth/config.toml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    enroll = sub.add_parser("enroll", help="enroll a biometric")
    esub = enroll.add_subparsers(dest="what", required=True)
    ef = esub.add_parser("face")
    ef.add_argument("--user")
    ef.add_argument("--add", action="store_true", help="add samples to an existing template")
    eg = esub.add_parser("finger")
    eg.add_argument("--user")

    sub.add_parser("list", help="show enrolled modalities")

    rm = sub.add_parser("remove", help="remove enrolled data")
    rsub = rm.add_subparsers(dest="what", required=True)
    rf = rsub.add_parser("face")
    rf.add_argument("--user")

    t = sub.add_parser("test", help="run the full pipeline without PAM")
    t.add_argument("--user")
    t.add_argument("--service")
    t.add_argument("--frames", action="store_true", help="print one diagnostic line per camera frame")

    d = sub.add_parser("doctor", help="check the environment")
    d.add_argument("--write-config", action="store_true")
    d.add_argument("--force", action="store_true", help="overwrite an existing config")

    sub.add_parser("gui", help="open the window (run as your normal user)")
    sub.add_parser("gui-helper", help="root side of the window; started by it through pkexec")

    pam = sub.add_parser("pam", help="enable/disable bioauth for a PAM service")
    psub = pam.add_subparsers(dest="action", required=True)
    for action in ("enable", "disable", "status"):
        sp = psub.add_parser(action)
        sp.add_argument("service", nargs="?")
        if action != "enable":
            sp.add_argument("--all", action="store_true", dest="all_services")
    return p


def _cmd_gui(args: argparse.Namespace) -> int:
    """The window runs as the user and reads only the default config, like its helper."""
    if args.config is not None:
        print("error: gui does not accept --config", file=sys.stderr)
        return EXIT_ERROR
    try:
        from bioauth.gui import app
    except ImportError as e:
        if (e.name or "").split(".")[0] != "PySide6" and "PySide6" not in str(e):
            raise
        print(
            f"error: the window needs PySide6, which can't be imported ({e}); "
            "install it with: pip install 'bioauth[gui]'",
            file=sys.stderr,
        )
        return EXIT_ERROR
    return app.run(["bioauth"])


def default_user(env: Mapping[str, str], getuser: Callable[[], str] = getpass.getuser) -> str:
    return env.get("SUDO_USER") or getuser()


def _cfg(args: argparse.Namespace, env: Mapping[str, str]) -> Config:
    override = args.config or env.get("BIOAUTH_CONFIG")
    if override:
        return load_config(override)
    return load_config(DEFAULT_PATH, require_root_owned=True)


def _need_root(geteuid: Callable[[], int]) -> bool:
    if geteuid() != 0:
        print("error: this command must be run as root (use sudo)", file=sys.stderr)
        return False
    return True


def _store_users(cfg: Config) -> list[str]:
    if cfg.face.store.type != "file":
        return []
    root = Path(cfg.face.store.options.get("root", "/var/lib/bioauth"))
    try:
        return sorted(p.name for p in root.iterdir() if p.is_dir())
    except OSError:
        return []


def _cmd_enroll_face(args, env, cfg: Config) -> int:  # noqa: ANN001
    from bioauth.face.enroll import EnrollLimits, enroll

    user = validate_user(args.user or default_user(env))
    tpl = enroll(
        user,
        camera=registry.build("camera", cfg.face.camera),
        detector=registry.build("detector", cfg.face.detector),
        embedder=registry.build("embedder", cfg.face.embedder),
        store=registry.build("store", cfg.face.store),
        add=args.add,
        limits=EnrollLimits.from_face_cfg(cfg.face),
        prompt=print,
    )
    print(f"enrolled {len(tpl.embeddings)} samples for {user}")
    return EXIT_OK


def _cmd_enroll_finger(args, env) -> int:  # noqa: ANN001
    user = validate_user(args.user or default_user(env))
    return subprocess.run(["fprintd-enroll", user], check=False).returncode  # noqa: S603


def _cmd_list(cfg: Config) -> int:
    store = registry.build("store", cfg.face.store)
    users = _store_users(cfg)
    if not users:
        print("no enrolled users")
    for u in users:
        try:
            tpl = store.load(u)
        except BioauthError as e:
            print(f"{u}: face: UNREADABLE ({e})")
            continue
        if tpl is None:
            print(f"{u}: none")
            continue
        parts = f" ({' + '.join(map(str, tpl.batches))})" if len(tpl.batches) > 1 else ""
        print(f"{u}: face: {len(tpl.embeddings)} samples{parts}, model {tpl.model_id}")
    return EXIT_OK


def _cmd_remove_face(args, env, cfg: Config) -> int:  # noqa: ANN001
    user = validate_user(args.user or default_user(env))
    registry.build("store", cfg.face.store).delete(user)
    print(f"removed face template for {user}")
    return EXIT_OK


def _fmt(v: object, spec: str = ".2f") -> str:
    return format(v, spec) if isinstance(v, int | float) else "-"


def _print_frame(info: dict) -> None:
    """One diagnostic line per frame: numbers and the rejecting gate only."""
    gate = info.get("gate")
    if gate == "liveness":
        print(f"liveness check live={_fmt(info.get('liveness'))}")
        return
    verdict = f"score={_fmt(info.get('score'))}" if gate is None else f"rejected={gate}"
    print(
        f"frame yaw={_fmt(info.get('yaw'), '+.2f')} pitch={_fmt(info.get('pitch'))} "
        f"face_ratio={_fmt(info.get('face_ratio'))} {verdict}"
    )


def _cmd_test(args, env, cfg: Config) -> int:  # noqa: ANN001
    user = validate_user(args.user or default_user(env))
    service = args.service or next(iter(cfg.policy.services), "")
    ctx = PamContext(user, service, "auth", "", "")
    ok, reason = policy.check(ctx, cfg.policy)
    print(f"policy: {'allow' if ok else 'deny'} ({reason}) for service={service!r} user={user}")
    if service and cfg.policy.services.get(service) == "lockscreen_only":
        print("note: lockscreen_only reads your real session state")
    lv = cfg.face.liveness
    if not cfg.face.enabled:
        pass
    elif lv.enabled:
        print(f"liveness: on (threshold {lv.threshold:.2f}, {lv.frames} frames, {lv.max_failures} tries)")
    else:
        print("liveness: OFF (photos can unlock)")
    modalities = registry.build_modalities(cfg)
    if args.frames:
        for m in modalities:
            if hasattr(m, "on_frame"):
                m.on_frame = _print_frame
    for m in modalities:
        print(f"modality {m.name}: available={m.is_available()} enrolled={m.is_enrolled(user)}")
    t0 = time.monotonic()
    req = AuthRequest(user, service, t0 + cfg.general.timeout_seconds)
    r = orchestrator.run(modalities, req, cfg.policy.mode)
    ms = int((time.monotonic() - t0) * 1000)
    score = f" score={r.score:.2f}" if r.score is not None else ""
    detail = f" detail={r.detail}" if r.detail else ""
    print(f"result: modality={r.modality} outcome={r.outcome.value}{score}{detail} ms={ms}")
    return EXIT_OK if r.outcome is Outcome.MATCH else EXIT_FAIL


def _cmd_pam(args, geteuid) -> int:  # noqa: ANN001
    if args.action != "status" and not _need_root(geteuid):
        return EXIT_FAIL
    if getattr(args, "all_services", False):
        if args.action == "enable":
            raise pam_config.PamConfigError("--all is not supported for enable")
        services = pam_config.list_enabled()
        if args.action == "status":
            print("enabled: " + (", ".join(services) if services else "none"))
            return EXIT_OK
        for s in services:
            pam_config.disable(s)
            print(f"{s}: disabled")
        if not services:
            print("nothing to disable")
        return EXIT_OK
    if not args.service:
        raise pam_config.PamConfigError("a service name or --all is required")
    if args.action == "status":
        print(f"{args.service}: {'enabled' if pam_config.status(args.service) else 'disabled'}")
    elif args.action == "enable":
        changed = pam_config.enable(args.service)
        print(f"{args.service}: {'enabled' if changed else 'already enabled'}")
    else:
        changed = pam_config.disable(args.service)
        print(f"{args.service}: {'disabled' if changed else 'was not enabled'}")
    return EXIT_OK


def main(
    argv: list[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    geteuid: Callable[[], int] = os.geteuid,
    doctor_fn: Callable[..., int] = doctor.run_doctor,
) -> int:
    # Before anything imports cv2: keep its warnings off the terminal.
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    env = os.environ if env is None else env
    args = build_parser().parse_args(argv)
    if args.cmd == "gui-helper":
        # Runs as root for an unprivileged window: it takes no options and only reads the default config.
        if args.config is not None:
            print("error: gui-helper does not accept --config", file=sys.stderr)
            return EXIT_ERROR
        from bioauth.admin import helper

        return helper.run()
    if args.cmd == "gui":
        return _cmd_gui(args)
    try:
        if args.cmd == "doctor":
            return doctor_fn(args.write_config, force=args.force)
        if args.cmd == "pam":
            return _cmd_pam(args, geteuid)
        if not _need_root(geteuid):
            return EXIT_FAIL
        if args.cmd == "enroll" and args.what == "finger":
            return _cmd_enroll_finger(args, env)
        cfg: Any = _cfg(args, env)
        if args.cmd == "enroll":
            return _cmd_enroll_face(args, env, cfg)
        if args.cmd == "list":
            return _cmd_list(cfg)
        if args.cmd == "remove":
            return _cmd_remove_face(args, env, cfg)
        if args.cmd == "test":
            return _cmd_test(args, env, cfg)
        return EXIT_ERROR
    except BioauthError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
