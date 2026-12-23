import os
import tomllib

import pytest

from bioauth.cli import doctor
from bioauth.core.config import parse_config


@pytest.fixture(autouse=True)
def _not_root_owned(monkeypatch):
    monkeypatch.setattr(doctor, "check_root_owned", lambda p: None)


@pytest.fixture
def env(tmp_path):
    by_id = tmp_path / "by-id"
    by_id.mkdir()
    for n in ("usb-Example_Cam-video-index0", "usb-Example_Cam-video-index1", "usb-Another_Cam-video-index0"):
        (by_id / n).write_text("")
    pam = tmp_path / "pam.d"
    pam.mkdir()
    (pam / "gdm-password").write_text("auth required pam_unix.so\n")
    (pam / "common-auth").write_text("")
    return dict(
        config_path=tmp_path / "etc" / "bioauth" / "config.toml",
        by_id_dir=by_id,
        models_dir=tmp_path / "models",
        store_root=tmp_path / "store",
        pam_dir=pam,
        sums_path=tmp_path / "sums",
        chown=lambda *a: None,
        run=lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()),
    )


def run(env, **kw):
    lines = []
    rc = doctor.run_doctor(out=lines.append, **{**env, **kw})
    return rc, "\n".join(lines)


def test_report(env):
    rc, text = run(env)
    assert rc == 0
    assert "usb-Example_Cam-video-index0" in text
    assert "index1" not in text
    assert "gdm-password" in text and "not enabled" in text
    assert "MISSING" in text
    assert "pam-auth-update" in text


def test_tools_section(env):
    present = {"curl", "sha256sum", "fprintd-list"}
    _, text = run(env, which=lambda n: f"/bin/{n}" if n in present else None)
    assert "curl or wget: OK" in text
    assert "sha256sum: OK" in text
    assert "loginctl: MISSING" in text
    assert "pamtester: missing" in text
    assert "v4l2-ctl: not found" in text
    assert "fprintd: OK" in text
    assert "python >= 3.11: OK" in text


def test_sessions_section_unavailable(env):
    _, text = run(env)
    assert "loginctl unavailable" in text


def test_sessions_section_lists_props():
    import json
    from types import SimpleNamespace

    def fake(cmd, **kw):
        if cmd[1] == "list-sessions":
            rows = [{"session": "2", "user": "alice"}, {"session": "3", "user": "bob"}]
            return SimpleNamespace(returncode=0, stdout=json.dumps(rows))
        return SimpleNamespace(
            returncode=0, stdout="Class=user\nType=wayland\nRemote=no\nState=active\nLockedHint=no\n"
        )

    lines = []
    doctor.report_sessions(lines.append, "alice", fake)
    text = "\n".join(lines)
    assert "2: Class=user Type=wayland Remote=no State=active LockedHint=no" in text
    assert "3:" not in text


def test_model_checksums(env):
    import hashlib

    md = env["models_dir"]
    md.mkdir()
    (md / "face_detection_yunet_2023mar.onnx").write_bytes(b"abc")
    (md / "face_recognition_sface_2021dec.onnx").write_bytes(b"def")
    good = hashlib.sha256(b"abc").hexdigest()
    env["sums_path"].write_text(
        f"{good}  face_detection_yunet_2023mar.onnx\n{'0' * 64}  face_recognition_sface_2021dec.onnx\n"
    )
    _, text = run(env)
    assert "yunet_2023mar.onnx: checksum OK" in text
    assert "sface_2021dec.onnx: CHECKSUM MISMATCH" in text


def test_liveness_models_checked(env):
    md = env["models_dir"]
    md.mkdir()
    (md / "MiniFASNetV2.onnx").write_bytes(b"x")
    env["sums_path"].write_text(f"{'0' * 64}  MiniFASNetV2.onnx\n")
    _, text = run(env)
    assert "MiniFASNetV1SE.onnx: MISSING" in text
    assert "MiniFASNetV2.onnx: CHECKSUM MISMATCH" in text


def _config_with(env, extra=""):
    p = env["config_path"]
    p.parent.mkdir(parents=True)
    p.write_text(doctor.render_config([], []).split("[face.liveness]")[0] + extra)
    return p


def test_liveness_reported_on(env):
    run(env, write_config=True, geteuid=lambda: 0)
    _, text = run(env, geteuid=lambda: 0)
    assert "liveness: on, type minifasnet, threshold 0.95" in text
    assert "default" not in text.split("liveness:")[1].splitlines()[0]


def test_liveness_section_missing_is_on_by_default(env):
    _config_with(env, "[fingerprint]\nenabled = false\n")
    _, text = run(env)
    assert "liveness: on" in text and "default" in text
    assert "WARNING" not in text


def test_liveness_disabled_warns(env):
    _config_with(env, "[face.liveness]\nenabled = false\n")
    _, text = run(env)
    assert "liveness: WARNING: disabled" in text and "photo" in text


def test_unloadable_config_does_not_crash(env):
    p = env["config_path"]
    p.parent.mkdir(parents=True)
    p.write_text("[face.liveness]\nthreshold = 5\n")
    rc, text = run(env)
    assert rc == 0 and "PROBLEM" in text and "liveness:" not in text


def test_default_sums_prefers_installed_copy(tmp_path):
    inst = tmp_path / "models.sha256"
    assert doctor._default_sums_path(inst) != inst  # absent: falls back to repo copy or None
    inst.write_text("x")
    assert doctor._default_sums_path(inst) == inst


def test_write_config_needs_root(env):
    rc, text = run(env, write_config=True, geteuid=lambda: 1000)
    assert rc == 1 and "requires root" in text
    assert not env["config_path"].exists()


def test_write_config(env):
    rc, _ = run(env, write_config=True, geteuid=lambda: 0)
    assert rc == 0
    p = env["config_path"]
    assert p.stat().st_mode & 0o777 == 0o644
    assert p.parent.stat().st_mode & 0o777 == 0o755
    data = tomllib.loads(p.read_text())
    cfg = parse_config(data)
    devs = cfg.face.camera.options["devices"]
    assert devs == sorted(devs) and len(devs) == 2
    assert all(d.startswith(str(env["by_id_dir"])) for d in devs)
    assert cfg.policy.services == {"gdm-password": "lockscreen_only"}
    assert cfg.face.liveness.enabled and cfg.face.liveness.component.type == "minifasnet"
    assert "model_v1se" in cfg.face.liveness.component.options


def test_refuse_overwrite_then_force(env):
    run(env, write_config=True, geteuid=lambda: 0)
    p = env["config_path"]
    p.write_text("# mine\n")
    rc, text = run(env, write_config=True, geteuid=lambda: 0)
    assert rc == 1 and "--force" in text
    assert p.read_text() == "# mine\n"
    rc, _ = run(env, write_config=True, force=True, geteuid=lambda: 0)
    assert rc == 0 and "[general]" in p.read_text()


def test_render_without_devices_parses():
    cfg = parse_config(tomllib.loads(doctor.render_config([], [])))
    assert cfg.policy.services == {}
    assert os.path.basename(cfg.face.camera.options["devices"][0]).startswith("<your-camera>")
