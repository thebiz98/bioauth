import pytest

from bioauth.cli import main as cli
from bioauth.core.errors import TemplateError


def test_parser_wiring():
    p = cli.build_parser()
    a = p.parse_args(["enroll", "face", "--user", "bob", "--add"])
    assert (a.cmd, a.what, a.user, a.add) == ("enroll", "face", "bob", True)
    assert p.parse_args(["enroll", "finger"]).what == "finger"
    assert p.parse_args(["remove", "face"]).what == "face"
    a = p.parse_args(["test", "--user", "bob", "--service", "sudo"])
    assert (a.user, a.service) == ("bob", "sudo")
    a = p.parse_args(["doctor", "--write-config", "--force"])
    assert a.write_config and a.force
    a = p.parse_args(["pam", "status", "--all"])
    assert (a.action, a.all_services) == ("status", True)
    assert p.parse_args(["pam", "enable", "sddm"]).service == "sddm"
    with pytest.raises(SystemExit):
        p.parse_args([])


@pytest.mark.parametrize(
    "argv",
    [
        ["list"],
        ["enroll", "face"],
        ["enroll", "finger"],
        ["remove", "face"],
        ["test"],
        ["pam", "enable", "sddm"],
        ["pam", "disable", "--all"],
    ],
)
def test_non_root_refused(argv, capsys):
    assert cli.main(argv, env={}, geteuid=lambda: 1000) == 1
    assert "root" in capsys.readouterr().err


def test_doctor_does_not_need_root():
    calls = []
    rc = cli.main(
        ["doctor", "--write-config"],
        env={},
        geteuid=lambda: 1000,
        doctor_fn=lambda w, **kw: calls.append((w, kw)) or 0,
    )
    assert rc == 0 and calls == [(True, {"force": False})]


def test_default_user():
    assert cli.default_user({"SUDO_USER": "carol"}, lambda: "root") == "carol"
    assert cli.default_user({}, lambda: "dave") == "dave"


def test_bioauth_error_exit_2(capsys, tmp_path):
    cfg = tmp_path / "missing.toml"
    rc = cli.main(["--config", str(cfg), "list"], env={}, geteuid=lambda: 0)
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_invalid_user_exit_2(capsys, tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("")
    rc = cli.main(["--config", str(cfg), "remove", "face", "--user", "../x"], env={}, geteuid=lambda: 0)
    assert rc == 2


def test_remove_uses_sudo_user(tmp_path, capsys):
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'[face.store]\ntype = "file"\nroot = "{tmp_path}/store"\n')
    rc = cli.main(["--config", str(cfg), "remove", "face"], env={"SUDO_USER": "carol"}, geteuid=lambda: 0)
    assert rc == 0
    assert "carol" in capsys.readouterr().out


def test_env_config_override_cli(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'[face.store]\ntype = "file"\nroot = "{tmp_path}/store"\n')
    rc = cli.main(["list"], env={"BIOAUTH_CONFIG": str(cfg)}, geteuid=lambda: 0)
    assert rc == 0


def test_validate_user_used():
    with pytest.raises(TemplateError):
        cli.validate_user("Bad Name")


def _run_test_cmd(monkeypatch, capsys, face):
    import argparse

    from bioauth.core.config import parse_config
    from bioauth.core.types import AuthResult, Outcome
    from tests.fakes import FakeModality

    cfg = parse_config({"face": face, "policy": {"allow_root": True}})
    result = AuthResult("face", Outcome.NO_MATCH, None, "spoof suspected live=0.10")
    monkeypatch.setattr(cli.registry, "build_modalities", lambda c: [FakeModality("face", result=result)])
    args = argparse.Namespace(user="alice", service="", frames=False)
    assert cli._cmd_test(args, {}, cfg) == cli.EXIT_FAIL
    return capsys.readouterr().out


def test_test_cmd_prints_liveness_on(monkeypatch, capsys):
    out = _run_test_cmd(monkeypatch, capsys, {"liveness": {"threshold": 0.9}})
    assert "liveness: on (threshold 0.90" in out and "live=0.10" in out


def test_test_cmd_prints_liveness_off(monkeypatch, capsys):
    out = _run_test_cmd(monkeypatch, capsys, {"liveness": {"enabled": False}})
    assert "liveness: OFF (photos can unlock)" in out


def test_print_frame_liveness(capsys):
    cli._print_frame({"gate": "liveness", "liveness": 0.987})
    assert "live=0.99" in capsys.readouterr().out


@pytest.mark.parametrize(
    "batches,shown", [([], "16 samples, model m"), ([8, 8], "16 samples (8 + 8), model m")]
)
def test_list_shows_batches(monkeypatch, capsys, batches, shown):
    from datetime import UTC, datetime

    import numpy as np

    from bioauth.core.config import parse_config
    from bioauth.core.types import FaceTemplateSet
    from tests.fakes import MemoryStore

    store = MemoryStore()
    store.save(FaceTemplateSet("alice", "m", [np.ones(2)] * 16, datetime.now(UTC), batches=batches))
    monkeypatch.setattr(cli.registry, "build", lambda *a: store)
    monkeypatch.setattr(cli, "_store_users", lambda cfg: ["alice"])
    assert cli._cmd_list(parse_config({})) == 0
    assert shown in capsys.readouterr().out
