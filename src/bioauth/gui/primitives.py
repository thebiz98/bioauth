"""Small widgets the window is built from. Colours and sizes come from `gui.theme`."""

from __future__ import annotations

from collections import deque
from datetime import datetime

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPen, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from bioauth.gui.theme import current_theme


class _Text(QLabel):
    """Wrapping plain-text label styled by its `role`."""

    role = ""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setProperty("role", self.role)
        self.setWordWrap(True)
        self.setText(text)


class Heading(_Text):
    role = "heading"


class Caption(_Text):
    role = "caption"


class _Title(_Text):
    role = "title"


class _Error(_Text):
    role = "error"


class _Button(QPushButton):
    variant = "secondary"

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setProperty("variant", self.variant)
        self.setAutoDefault(True)  # Enter activates the focused button


class PrimaryButton(_Button):
    variant = "primary"


class SecondaryButton(_Button):
    pass


class DangerButton(_Button):
    variant = "danger"


class Card(QFrame):
    """A titled surface; add content with `add` or through `body`."""

    def __init__(self, title: str, body: QWidget | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "card")
        m = current_theme().metrics.spacing
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(m.l, m.m, m.l, m.l)
        self.body.setSpacing(m.s)
        self.title = _Title(title)
        self.body.addWidget(self.title)
        if body is not None:
            self.add(body)

    def add(self, widget: QWidget) -> None:
        self.body.addWidget(widget)


PILL_MARKS = {"neutral": "•", "ok": "✓", "warn": "!", "error": "✕"}


class StatusPill(QLabel):
    """State as a mark and words, so it never depends on colour alone."""

    def __init__(self, text: str = "", kind: str = "neutral", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.set_status(kind, text)

    def set_status(self, kind: str, text: str) -> None:
        self.kind = kind
        self.setText(f"{PILL_MARKS[kind]} {text}")
        self.setAccessibleName(text)
        self.setProperty("pill", kind)
        self.style().unpolish(self)
        self.style().polish(self)


class Switch(QAbstractButton):
    """On/off switch that only asks: a click emits `toggle_requested`, `set_state` moves it."""

    toggle_requested = Signal(bool)

    def __init__(self, accessible_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)  # gives assistive technology the on/off state
        self.setAccessibleName(accessible_name)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def set_state(self, on: bool) -> None:
        self.setChecked(on)

    def nextCheckState(self) -> None:
        self.toggle_requested.emit(not self.isChecked())

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.isAutoRepeat():
            self.click()
        else:
            super().keyPressEvent(event)

    def sizeHint(self) -> QSize:
        px = current_theme().metrics.type.body
        return QSize(round(px * 3.2), round(px * 1.9))

    def paintEvent(self, event: QEvent) -> None:
        p = current_theme().palette
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            painter.setOpacity(0.45)
        ring = max(2.0, self.height() * 0.09)
        if self.hasFocus():
            painter.setPen(QPen(QColor(p.accent), ring))
            r = QRectF(self.rect()).adjusted(ring / 2, ring / 2, -ring / 2, -ring / 2)
            painter.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        track = QRectF(self.rect()).adjusted(2 * ring, 2 * ring, -2 * ring, -2 * ring)
        on = self.isChecked()
        painter.setPen(QPen(QColor(p.accent if on else p.border_strong), 1.5))
        painter.setBrush(QColor(p.accent if on else p.surface_alt))
        painter.drawRoundedRect(track, track.height() / 2, track.height() / 2)
        radius = track.height() / 2 - 2.5
        cx = track.right() - track.height() / 2 if on else track.left() + track.height() / 2
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.on_accent if on else p.border_strong))
        painter.drawEllipse(QPointF(cx, track.center().y()), radius, radius)


class LockIcon(QWidget):
    """A painted padlock."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        side = current_theme().metrics.type.body
        self.setFixedSize(side, side)

    def paintEvent(self, event: QEvent) -> None:
        colour = QColor(current_theme().palette.text_muted)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        painter.setPen(QPen(colour, w * 0.12))
        painter.drawArc(QRectF(w * 0.28, h * 0.1, w * 0.44, h * 0.6), 0, 180 * 16)
        painter.drawLine(QPointF(w * 0.28, h * 0.4), QPointF(w * 0.28, h * 0.5))
        painter.drawLine(QPointF(w * 0.72, h * 0.4), QPointF(w * 0.72, h * 0.5))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colour)
        painter.drawRoundedRect(QRectF(w * 0.14, h * 0.45, w * 0.72, h * 0.5), w * 0.1, w * 0.1)


class FormRow(QWidget):
    """Label, editor and unit, with an inline error and a locked state that says why."""

    def __init__(
        self,
        label: str,
        editor: QWidget,
        *,
        tooltip: str = "",
        unit: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        m = current_theme().metrics
        self.editor = editor
        self._tooltip = tooltip
        self.label = QLabel(label)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setWordWrap(True)
        self.label.setFixedWidth(m.type.body * 11)
        self.label.setBuddy(editor)
        editor.setAccessibleName(label)
        for widget in (self.label, editor):
            widget.setToolTip(tooltip)
        self.unit = Caption(unit)
        self.unit.setWordWrap(False)
        self.unit.setVisible(bool(unit))
        self.error = _Error()
        self.lock_icon = LockIcon()
        self.reason = Caption()

        line = QHBoxLayout()
        line.setSpacing(m.spacing.s)
        line.addWidget(self.label)
        line.addWidget(editor, 1)
        line.addWidget(self.unit)
        lock = QHBoxLayout()
        lock.setSpacing(m.spacing.xs)
        lock.addWidget(self.lock_icon, 0, Qt.AlignmentFlag.AlignTop)
        lock.addWidget(self.reason, 1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(m.spacing.xs)
        outer.addLayout(line)
        outer.addLayout(lock)
        outer.addWidget(self.error)
        self.set_locked(None)
        self.set_error("")

    def set_error(self, text: str) -> None:
        self.error.setText(f"{PILL_MARKS['error']} {text}" if text else "")
        self.error.setVisible(bool(text))
        self._describe()

    def set_locked(self, reason: str | None) -> None:
        """`None` unlocks; a string disables the editor and shows why."""
        locked = reason is not None
        self.editor.setEnabled(not locked)
        self.reason.setText(reason or "")
        self.reason.setVisible(locked)
        self.lock_icon.setVisible(locked)
        self._describe()

    def _describe(self) -> None:
        parts = (self._tooltip, self.reason.text(), self.error.text())
        self.editor.setAccessibleDescription(". ".join(part for part in parts if part))


class MessageLog(QPlainTextEdit):
    """Append-only, plain-text log of what the window did; keeps the newest `LIMIT` entries."""

    LIMIT = 500
    LEVELS = {"info": "", "ok": "OK: ", "warn": "Warning: ", "error": "Error: "}

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.entries: deque[tuple[str, str, str]] = deque(maxlen=self.LIMIT)  # time, level, text
        self.setReadOnly(True)
        self.setUndoRedoEnabled(False)
        self.setMaximumBlockCount(self.LIMIT)
        self.setTabChangesFocus(True)
        self.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.setAccessibleName("Messages")

    def add(self, level: str, text: str, now: datetime | None = None) -> None:
        if level not in self.LEVELS:
            raise ValueError(f"unknown level {level!r}")
        # U+2028 breaks the line inside one block, so one entry stays one block.
        entry = ((now or datetime.now()).strftime("%H:%M:%S"), level, "\u2028".join(text.splitlines()))
        self.entries.append(entry)
        bar = self.verticalScrollBar()
        follow = bar.value() >= bar.maximum()
        self._write(entry)
        if follow:
            bar.setValue(bar.maximum())

    def _write(self, entry: tuple[str, str, str]) -> None:
        stamp, level, text = entry
        p = current_theme().palette
        colour = {"info": p.text, "ok": p.success, "warn": p.warn, "error": p.danger}[level]
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.document().isEmpty():
            cursor.insertBlock()
        muted, shade = QTextCharFormat(), QTextCharFormat()
        muted.setForeground(QColor(p.text_muted))
        shade.setForeground(QColor(colour))
        cursor.insertText(f"{stamp}  ", muted)
        cursor.insertText(self.LEVELS[level] + text, shade)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        # Colours are stored in the text, so rewrite it when the theme changes.
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "entries"):
            self.clear()
            for entry in self.entries:
                self._write(entry)
