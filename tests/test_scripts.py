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


@needs_sh
def test_install_preflight_lists_all_missing(tmp_path):
    sh = shutil.which("sh")
    needed = ["python3", "dirname", "cat", "id", "stat", "grep", "mkdir"]
    real = {n: shutil.which(n) for n in needed}
    if sh is None or not all(real.values()):
        pytest.skip("required binaries not available")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, path in real.items():
        (bindir / name).symlink_to(os.path.realpath(path))
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(ROOT / "models" / "models.sha256", models / "models.sha256")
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
    out = r.stdout + r.stderr
    assert r.returncode != 0
    for item in ("sha256sum", "loginctl", "curl or wget", "apt install"):
        assert item in out
    assert not prefix.exists()
    assert not (tmp_path / "etc").exists()
