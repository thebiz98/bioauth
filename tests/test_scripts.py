import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted([*(ROOT / "scripts").glob("*.sh"), *(ROOT / ".githooks").glob("*")])
needs_sh = pytest.mark.skipif(shutil.which("sh") is None, reason="sh not available")


@needs_sh
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_syntax(script):
    r = subprocess.run(["sh", "-n", str(script)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@needs_sh
@pytest.mark.skipif(os.geteuid() == 0, reason="tests the non-root refusal")
@pytest.mark.parametrize("name", ["install.sh", "uninstall.sh"])
def test_refuses_non_root(name, tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "BIOAUTH_INSTALL_ALLOW_NONROOT"}
    env.update(PREFIX=str(tmp_path / "p"), ETC=str(tmp_path / "e"), VARLIB=str(tmp_path / "v"))
    r = subprocess.run(["sh", str(ROOT / "scripts" / name)], capture_output=True, text=True, env=env)
    assert r.returncode != 0
    assert "root" in r.stderr
    assert not (tmp_path / "p").exists()


@needs_sh
def test_install_rejects_unknown_arg():
    script = str(ROOT / "scripts" / "install.sh")
    r = subprocess.run(["sh", script, "--bogus"], capture_output=True, text=True)
    assert r.returncode == 2


def _pinned():
    return [
        line.split()[1]
        for line in (ROOT / "models" / "models.sha256").read_text().splitlines()
        if line.strip()
    ]


def test_all_models_are_pinned_and_fetched():
    names = _pinned()
    assert {"MiniFASNetV1SE.onnx", "MiniFASNetV2.onnx"} <= set(names)
    fetch = (ROOT / "scripts" / "fetch_models.sh").read_text()
    for n in names:
        assert n in fetch


@needs_sh
def test_fetch_verifies_all_before_installing(tmp_path):
    """A bad hash must stop the script with nothing installed (fake curl, no network)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    curl = bindir / "curl"
    curl.write_text(
        '#!/bin/sh\nwhile [ $# -gt 0 ]; do [ "$1" = "-o" ] && out="$2"; shift; done\necho fake > "$out"\n'
    )
    curl.chmod(0o755)
    dest = tmp_path / "dest"
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}
    r = subprocess.run(
        ["sh", str(ROOT / "scripts" / "fetch_models.sh"), str(dest)], capture_output=True, text=True, env=env
    )
    assert r.returncode != 0
    assert "checksum mismatch" in r.stderr
    assert not dest.exists() or not list(dest.iterdir())


@needs_sh
@pytest.mark.parametrize("have", ["none", "older-two"])
def test_install_incomplete_models_need_download_tool(tmp_path, have):
    """Only the two older models (or none) must not count as a verified set: the installer wants curl/wget."""
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(ROOT / "models" / "models.sha256", models / "models.sha256")
    if have == "older-two":
        for n in ("face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx"):
            (models / n).write_bytes(b"x")
    r = _run_install_preflight(tmp_path, models)
    assert r.returncode != 0
    assert "curl or wget" in r.stdout + r.stderr


@needs_sh
def test_install_preflight_lists_all_missing(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(ROOT / "models" / "models.sha256", models / "models.sha256")
    r = _run_install_preflight(tmp_path, models)
    out = r.stdout + r.stderr
    assert r.returncode != 0
    for item in ("sha256sum", "loginctl", "curl or wget", "apt install"):
        assert item in out
    assert not (tmp_path / "opt" / "bioauth").exists()
    assert not (tmp_path / "etc").exists()


def _run_install_preflight(tmp_path, models, extra=()):
    sh = shutil.which("sh")
    needed = ["python3", "dirname", "cat", "id", "stat", "grep", "mkdir", *extra]
    real = {n: shutil.which(n) for n in needed}
    if sh is None or not all(real.values()):
        pytest.skip("required binaries not available")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, path in real.items():
        (bindir / name).symlink_to(os.path.realpath(path))
    os_release = tmp_path / "os-release"
    os_release.write_text("ID=ubuntu\nID_LIKE=debian\n")
    prefix = tmp_path / "opt" / "bioauth"
    env = {
        "PATH": str(bindir),
        "BIOAUTH_INSTALL_ALLOW_NONROOT": "1",
        "PREFIX": str(prefix),
        "ETC": str(tmp_path / "etc"),
        "VARLIB": str(tmp_path / "var"),
        "BINDIR": str(tmp_path / "sbin"),
        "BIOAUTH_MODELS_DIR": str(models),
        "OS_RELEASE": str(os_release),
    }
    r = subprocess.run(
        [os.path.realpath(sh), str(ROOT / "scripts" / "install.sh")], capture_output=True, text=True, env=env
    )
    return r


@needs_sh
@pytest.mark.parametrize(
    ("case", "needs_download"),
    [("all-four", False), ("one-corrupt", True), ("one-missing", True), ("older-two-only", True)],
)
def test_install_model_set_decides_whether_download_is_needed(tmp_path, case, needs_download):
    """A verified full set needs no curl/wget; any gap or bad hash does."""
    import hashlib

    names = ["face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx"]
    names += ["MiniFASNetV1SE.onnx", "MiniFASNetV2.onnx"]
    models = tmp_path / "models"
    models.mkdir()
    sums = []
    for n in names:
        data = n.encode()
        (models / n).write_bytes(data)
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {n}")
    (models / "models.sha256").write_text("\n".join(sums) + "\n")
    if case == "one-corrupt":
        (models / names[3]).write_bytes(b"tampered")
    elif case == "one-missing":
        (models / names[3]).unlink()
    elif case == "older-two-only":
        (models / names[2]).unlink()
        (models / names[3]).unlink()
    r = _run_install_preflight(tmp_path, models, extra=("sha256sum",))
    out = r.stdout + r.stderr
    assert r.returncode != 0  # loginctl is not on the test PATH
    assert "loginctl" in out
    assert ("curl or wget" in out) is needs_download
