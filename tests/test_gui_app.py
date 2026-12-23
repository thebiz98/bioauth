from __future__ import annotations

import builtins

import pytest

from bioauth.cli.main import main as cli_main


def test_gui_without_pyside_says_how_to_install(monkeypatch, capsys) -> None:
    real = builtins.__import__

    def fake(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "bioauth.gui" and fromlist and "app" in fromlist:
            raise ImportError("No module named 'PySide6'", name="PySide6")
        return real(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake)
    assert cli_main(["gui"], geteuid=lambda: 1000) == 2
    assert "bioauth[gui]" in capsys.readouterr().err


def test_gui_refuses_config(capsys) -> None:
    assert cli_main(["--config", "/x", "gui"]) == 2
    assert "--config" in capsys.readouterr().err


def test_refuses_root_and_no_display(capsys) -> None:
    pytest.importorskip("PySide6")
    from bioauth.gui import app

    assert app.run([], env={"DISPLAY": ":0"}, geteuid=lambda: 0) == 2
    assert "root" in capsys.readouterr().err
    assert app.run([], env={}, geteuid=lambda: 1000) == 2
    assert "display" in capsys.readouterr().err


def test_runs_and_closes(qapp, monkeypatch) -> None:
    from bioauth.gui import app
    from tests.gui_fakes import FakeClient, FakeWorker

    closed = []

    class Window:
        def __init__(self, worker, client) -> None:
            self.client = client

        def show(self) -> None:
            closed.append("show")

        def close(self) -> None:
            closed.append("close")

    client = FakeClient()
    client.drain = lambda: closed.append("drain")
    monkeypatch.setattr(app, "CameraWorker", FakeWorker)
    monkeypatch.setattr(app, "HelperClient", lambda: client)
    monkeypatch.setattr(app, "MainWindow", Window)
    monkeypatch.setattr(qapp, "exec", lambda: 0)
    monkeypatch.setattr(app, "apply_theme", lambda a: None)
    assert app.run([], env={"DISPLAY": ":0"}, geteuid=lambda: 1000) == 0
    assert closed == ["show", "drain"] and client.closed
    assert qapp.desktopFileName() == "org.bioauth.gui"
    assert not app.draw_icon().isNull()
