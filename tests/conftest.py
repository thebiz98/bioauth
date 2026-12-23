"""Shared fixtures. Nothing here may import PySide6 at module level."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(scope="session")
def qapp():
    """The one QApplication of the test run, on the offscreen platform."""
    pytest.importorskip("PySide6")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])
