"""The CLI and the PAM entry must work without PySide6."""

from __future__ import annotations

import subprocess
import sys


def test_core_entry_points_do_not_import_pyside() -> None:
    code = (
        "import sys, bioauth.cli.main, bioauth.cli.pam_entry, bioauth.gui\n"
        "sys.exit(any(name.split('.')[0] == 'PySide6' for name in sys.modules))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
