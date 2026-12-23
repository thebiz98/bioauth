from __future__ import annotations

from datetime import datetime

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QLineEdit  # noqa: E402

from bioauth.gui import theme  # noqa: E402
from bioauth.gui.primitives import Card, FormRow, MessageLog, StatusPill, Switch  # noqa: E402


def test_switch_asks_and_moves_only_when_told(qapp) -> None:
    switch = Switch("Face unlock at the lock screen")
    asked: list[bool] = []
    switch.toggle_requested.connect(asked.append)
    switch.show()
    QTest.mouseClick(switch, Qt.MouseButton.LeftButton)
    QTest.keyClick(switch, Qt.Key.Key_Space)
    QTest.keyClick(switch, Qt.Key.Key_Return)
    assert asked == [True, True, True] and not switch.isChecked()
    switch.set_state(True)
    assert switch.isChecked() and asked == [True, True, True]
    QTest.keyClick(switch, Qt.Key.Key_Space)
    assert asked[-1] is False and switch.isChecked()
    assert switch.accessibleName() == "Face unlock at the lock screen"
    assert switch.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert not switch.grab().isNull()


def test_status_pill_says_it_in_words(qapp) -> None:
    pill = StatusPill("Not enrolled")
    pill.set_status("warn", "Low light")
    assert "Low light" in pill.text() and pill.property("pill") == "warn"
    with pytest.raises(KeyError):
        pill.set_status("purple", "x")


def test_form_row_error_and_lock(qapp) -> None:
    editor = QLineEdit()
    row = FormRow("Threshold", editor, tooltip="Higher is stricter", unit="s")
    card = Card("Matching", row)
    card.show()
    assert editor.accessibleName() == "Threshold" and editor.toolTip() == "Higher is stricter"
    assert not row.error.isVisible() and not row.lock_icon.isVisible()
    row.set_error("Too high")
    assert row.error.isVisible() and "Too high" in editor.accessibleDescription()
    row.set_locked("Change it in the file.")
    assert not editor.isEnabled() and row.lock_icon.isVisible() and row.reason.isVisible()
    row.set_locked(None)
    row.set_error("")
    assert editor.isEnabled() and not row.reason.isVisible() and not row.error.isVisible()


def test_message_log_is_plain_and_bounded(qapp) -> None:
    log = MessageLog()
    log.add("error", "<b>bold</b>\nnext", now=datetime(2000, 1, 1, 9, 8, 7))
    assert log.document().blockCount() == 1
    assert log.toPlainText() == "09:08:07  Error: <b>bold</b>\nnext"
    for i in range(MessageLog.LIMIT + 20):
        log.add("info", f"message {i}")
    assert len(log.entries) == log.document().blockCount() == MessageLog.LIMIT
    assert log.toPlainText().endswith(f"message {MessageLog.LIMIT + 19}")
    with pytest.raises(ValueError):
        log.add("loud", "x")


def test_message_log_recolours_on_theme_change(qapp, monkeypatch) -> None:
    log = MessageLog()
    for dark, palette in ((False, theme.LIGHT), (True, theme.DARK)):
        monkeypatch.setattr(theme, "_is_dark", lambda app, dark=dark: dark)
        theme.apply_theme(qapp)
        if not log.entries:
            log.add("ok", "saved")
        qapp.processEvents()
        fragments = log.document().firstBlock().textFormats()
        assert fragments[-1].format.foreground().color().name() == palette.success
