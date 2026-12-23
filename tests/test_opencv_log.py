"""OPENCV_LOG_LEVEL must be in place before cv2 is imported; checked in fresh interpreters."""

import os
import subprocess
import sys

import pytest

# The entry points run without root or config here: only their environment set-up matters.
CLI = "from bioauth.cli.main import main; main(['list'], geteuid=lambda: 1000)"
PAM = (
    "from bioauth.cli.pam_entry import main; "
    "main(env={}, arm=lambda s: None, setup_log=lambda l: None, log=lambda *a: None, "
    "load=lambda *a, **k: (_ for _ in ()).throw(OSError()))"
)


def _python(code: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "OPENCV_LOG_LEVEL"}
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)


@pytest.mark.parametrize("entry", [CLI, PAM])
def test_entry_points_silence_opencv_warnings(entry):
    check = (
        "import sys; assert 'cv2' not in sys.modules; "
        "import cv2; cv2.imread('/nonexistent.png'); print(cv2.utils.logging.getLogLevel())"
    )
    r = _python(f"{entry}\n{check}")
    assert r.stdout.split()[-1] == "2"  # LOG_LEVEL_ERROR
    assert "WARN" not in r.stderr
