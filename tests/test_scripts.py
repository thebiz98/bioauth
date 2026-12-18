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
