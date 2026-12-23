"""The config editor: tabs rendered from `admin.fields`, saved through the helper (LLD 13).

The file is read once, as the user; the helper checks everything again before writing."""

from __future__ import annotations

import copy
import os
import tomllib
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from bioauth.admin.config_edit import digest, read_config_bytes
from bioauth.admin.fields import FIELDS, TABS, Field, check_value, current_values
from bioauth.cli import doctor
from bioauth.core.config import DEFAULT_PATH, Config, parse_config
from bioauth.core.errors import BioauthError
from bioauth.gui.primitives import (
    Caption,
    FlowLayout,
    FormRow,
    Heading,
    LockIcon,
    PrimaryButton,
    SecondaryButton,
)
from bioauth.gui.theme import current_theme

RULES = {"lockscreen_only": "lock screen only", "allow": "always"}
CREATE_HINT = "Create it in a terminal with:\nsudo bioauth doctor --write-config\nthen press Reload file."


@dataclass(frozen=True)
class Loaded:
    """One version of the config file: what it parses to, its raw tables and its hash."""

    cfg: Config
    data: dict[str, Any]
    sha256: str


def read_config(path: str, uid: int = 0) -> Loaded:
    """Read the file once, with the ownership checks of `load_config`. Raises BioauthError."""
    raw = read_config_bytes(path, uid)[0]
    try:
        data = tomllib.loads(raw.decode("utf-8"))
        return Loaded(parse_config(data), data, digest(raw))
    except BioauthError:
        raise
    except Exception as e:
        raise BioauthError("the file is not a valid config") from e


def camera_name(path: str) -> str:
    """A readable name for a /dev/v4l/by-id path."""
    name = os.path.basename(path).removeprefix("usb-")
    name = name.split("-video-index")[0]
    return name.replace("_", " ") or path


def merged(data: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(data)
    for key, value in changes.items():
        *path, name = key.split(".")
        table = out
        for part in path:
            table = table.setdefault(part, {})
        table[name] = value
    if "face.camera.devices" in changes:
        out["face"]["camera"].setdefault("type", "opencv")
    return out


def _decimals(value: float) -> int:
    return len(f"{value:.4f}".rstrip("0").partition(".")[2])


class _NoWheel(QObject):
    """A scroll over an unfocused spin box or combo box scrolls the page instead of changing it."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Wheel and not obj.hasFocus():
            event.ignore()
            return True
        return False


class CameraList(QWidget):
    """The camera order: the first that opens is used."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        m = current_theme().metrics
        self._connected: list[str] = []
        self.list = QListWidget()
        self.list.setAccessibleName("Camera order")
        self.list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.list.setMinimumHeight(m.type.body * 7)
        self.list.setMaximumHeight(m.type.body * 11)
        self.up = SecondaryButton("Move up")
        self.down = SecondaryButton("Move down")
        self.remove = SecondaryButton("Remove")
        self.available = QComboBox()
        self.available.setAccessibleName("Connected camera to add")
        self.available.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.available.setMinimumContentsLength(12)
        self.add = SecondaryButton("Add")
        self.up.clicked.connect(lambda: self._move(-1))
        self.down.clicked.connect(lambda: self._move(1))
        self.remove.clicked.connect(self._remove)
        self.add.clicked.connect(self._add)
        QShortcut(
            QKeySequence.StandardKey.Delete,
            self.list,
            self._remove,
            context=Qt.ShortcutContext.WidgetShortcut,
        )
        self.list.currentRowChanged.connect(lambda _row: self._enable())

        buttons = QWidget()
        flow = FlowLayout(buttons)
        for button in (self.up, self.down, self.remove):
            flow.addWidget(button)
        adding = QHBoxLayout()
        adding.addWidget(self.available, 1)
        adding.addWidget(self.add)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(m.spacing.s)
        layout.addWidget(self.list)
        layout.addWidget(buttons)
        layout.addLayout(adding)

    def devices(self) -> list[str]:
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())]

    def set_devices(self, devices: list[str], connected: list[str]) -> None:
        self._connected = connected
        self.list.clear()
        for path in devices:
            self._append(path)
        if devices:
            self.list.setCurrentRow(0)
        self._refresh()

    def _append(self, path: str) -> None:
        present = path in self._connected or os.path.exists(path)
        item = QListWidgetItem(camera_name(path) + ("" if present else "  (not connected)"))
        item.setData(Qt.ItemDataRole.UserRole, path)
        item.setToolTip(path)
        self.list.addItem(item)

    def _refresh(self) -> None:
        listed = set(self.devices())
        self.available.clear()
        for path in self._connected:
            if path not in listed:
                self.available.addItem(camera_name(path), path)
                self.available.setItemData(self.available.count() - 1, path, Qt.ItemDataRole.ToolTipRole)
        if not self.available.count():
            self.available.setPlaceholderText("No other camera connected")
        self._enable()

    def _enable(self) -> None:
        row = self.list.currentRow()
        self.up.setEnabled(row > 0)
        self.down.setEnabled(0 <= row < self.list.count() - 1)
        self.remove.setEnabled(row >= 0)
        self.add.setEnabled(self.available.count() > 0)
        self.available.setEnabled(self.available.count() > 0)

    def _move(self, step: int) -> None:
        row = self.list.currentRow()
        if not 0 <= row + step < self.list.count() or row < 0:
            return
        item = self.list.takeItem(row)
        self.list.insertItem(row + step, item)
        self.list.setCurrentRow(row + step)
        self._enable()
        self.changed.emit()

    def _remove(self) -> None:
        row = self.list.currentRow()
        if row >= 0:
            self.list.takeItem(row)
            self._refresh()
            self.changed.emit()

    def _add(self) -> None:
        path = self.available.currentData()
        if path:
            self._append(path)
            self.list.setCurrentRow(self.list.count() - 1)
            self._refresh()
            self.changed.emit()


class _Page(QWidget):
    """One tab. Scrolls by itself in the wide layout; in the narrow one the whole window scrolls."""

    def __init__(self, form: QWidget) -> None:
        super().__init__()
        self.form = form
        self.area: QScrollArea | None = None
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.addWidget(form)

    def set_scrolling(self, on: bool) -> None:
        if on and self.area is None:
            self.area = QScrollArea()
            self.area.setFrameShape(QScrollArea.Shape.NoFrame)
            self.area.setWidgetResizable(True)
            self.box.removeWidget(self.form)
            self.area.setWidget(self.form)
            self.box.addWidget(self.area)
        elif not on and self.area is not None:
            self.form = self.area.takeWidget()
            self.box.removeWidget(self.area)
            self.area.deleteLater()
            self.area = None
            self.box.addWidget(self.form)


class ConfigPanel(QWidget):
    """Editors for `FIELDS`. Save sends only the changed keys, with the hash of the file as loaded."""

    loaded = Signal(object)  # Config, or None if the file can't be used
    save_requested = Signal(dict, str)

    def __init__(
        self,
        path: str = DEFAULT_PATH,
        *,
        uid: int = 0,
        by_id_dir: str = doctor.BY_ID_DIR,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        m = current_theme().metrics.spacing
        self.path, self.uid, self.by_id_dir = path, uid, by_id_dir
        self.current: Loaded | None = None
        self.rows: dict[str, FormRow] = {}
        self._initial: dict[str, Any] = {}
        self._errors: dict[str, str] = {}
        self._notes: dict[str, str] = {}  # values in the file that the window would not accept
        self._busy = self._saving = False
        self._scrolling = True
        self._wheel = _NoWheel(self)

        title = Heading("Settings")
        self.banner = Caption()
        self.problem = QWidget()
        self.problem_title = Heading()
        self.problem_text = QLabel()
        self.problem_text.setTextFormat(Qt.TextFormat.PlainText)
        self.problem_text.setWordWrap(True)
        self.problem_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        problem = QVBoxLayout(self.problem)
        problem.setContentsMargins(0, m.l, 0, m.l)
        problem.addWidget(self.problem_title)
        problem.addWidget(self.problem_text)
        problem.addStretch()

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.currentChanged.connect(lambda _i: self._size_pages())

        self.reload_button = SecondaryButton("Reload file")
        self.reload_button.setToolTip("Read the config file again, dropping unsaved changes")
        self.revert_button = SecondaryButton("Revert")
        self.revert_button.setToolTip("Undo your unsaved changes")
        self.save_button = PrimaryButton("Save")
        self.reload_button.clicked.connect(self.reload)
        self.revert_button.clicked.connect(self.revert)
        self.save_button.clicked.connect(self._save)
        footer = QWidget()
        flow = FlowLayout(footer)
        for button in (self.save_button, self.revert_button, self.reload_button):
            flow.addWidget(button)
        self.note = Caption("Saving asks for an administrator password.")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(m.l, m.m, m.l, m.m)
        layout.setSpacing(m.s)
        layout.addWidget(title)
        layout.addWidget(self.banner)
        layout.addWidget(self.problem, 1)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(footer)
        layout.addWidget(self.note)
        self.banner.hide()

    # ------------------------------------------------------------ loading

    def reload(self) -> None:
        self._set_banner("")
        try:
            self.current = read_config(self.path, self.uid)
        except BioauthError as e:
            self.current = None
            self._build()
            missing = not os.path.lexists(self.path)
            self.problem_title.setText("No config file yet" if missing else "The config file can't be used")
            reason = f"Looked for {self.path}." if missing else str(e)
            fix = CREATE_HINT if missing else "Fix the file, then press Reload file."
            self.problem_text.setText(f"{reason}\n\n{fix}")
        else:
            self._build()
        ok = self.current is not None
        self.problem.setVisible(not ok)
        self.tabs.setVisible(ok)
        for widget in (self.save_button, self.revert_button, self.note):
            widget.setVisible(ok)
        self.loaded.emit(self.current.cfg if ok else None)

    def _build(self) -> None:
        index = max(0, self.tabs.currentIndex())
        while self.tabs.count():
            page = self.tabs.widget(0)
            self.tabs.removeTab(0)
            page.deleteLater()
        self.rows, self._initial, self._notes, self._errors = {}, {}, {}, {}
        if self.current is not None:
            values = current_values(self.current.cfg)
            for tab in TABS:
                page = _Page(self._form(tab, values))
                page.set_scrolling(self._scrolling)
                self.tabs.addTab(page, tab)
            self.tabs.setCurrentIndex(index)
            self._size_pages()
        self._validate()

    def _form(self, tab: str, values: dict[str, Any]) -> QWidget:
        m = current_theme().metrics.spacing
        form = QWidget()
        layout = QVBoxLayout(form)
        layout.setContentsMargins(0, m.m, m.s, m.s)
        layout.setSpacing(m.m)
        fields = [f for f in FIELDS if f.tab == tab]
        camera = self.current.cfg.face.camera.type
        editable = [f for f in fields if f.editable and not (f.kind == "devices" and camera != "opencv")]
        for f in editable:
            layout.addWidget(self._row(f, values[f.key]))
        locked = [f for f in fields if f not in editable]
        if locked:
            title = Caption("Set in the config file (read-only here)")
            title.setProperty("role", "title")
            layout.addSpacing(m.s if editable else 0)
            layout.addWidget(title)
            groups: dict[str, list[Field]] = {}
            for f in locked:
                groups.setdefault(f.reason or "Only used with the opencv camera.", []).append(f)
            for reason, group in groups.items():
                layout.addWidget(self._reason(reason))
                for f in group:
                    row = self._row(f, values[f.key])
                    row.set_locked(reason, show=False)
                    layout.addWidget(row)
        layout.addStretch()
        return form

    @staticmethod
    def _reason(text: str) -> QWidget:
        widget = QWidget()
        line = QHBoxLayout(widget)
        line.setContentsMargins(0, current_theme().metrics.spacing.xs, 0, 0)
        line.addWidget(LockIcon(), 0, Qt.AlignmentFlag.AlignTop)
        line.addWidget(Caption(text), 1)
        return widget

    def _row(self, f: Field, value: Any) -> FormRow:
        editor = self._editor(f, value) if f.editable else self._readonly(f, value)
        tooltip = f.help
        if f.minimum is not None and f.editable:
            tooltip += f" Allowed: {f.minimum:g} to {f.maximum:g}."
        row = FormRow(f.label, editor, tooltip=tooltip, unit=f.unit)
        self.rows[f.key] = row
        if isinstance(editor, CameraList):
            # The list needs the full width: the label goes on its own line.
            line = row.layout().itemAt(0).layout()
            line.removeWidget(editor)
            line.addStretch()
            row.layout().insertWidget(1, editor)
            row.label.setFixedWidth(current_theme().metrics.type.body * 20)
        return row

    def _readonly(self, f: Field, value: Any) -> QWidget:
        if f.kind == "services":
            text = "\n".join(f"{name}: {RULES.get(rule, rule)}" for name, rule in value.items()) or "None"
            label = QLabel(text)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            return label
        if isinstance(value, bool):
            text = "On" if value else "Off"
        elif isinstance(value, list):
            text = ", ".join(map(str, value))
        else:
            text = "" if value is None else str(value)
        edit = QLineEdit(text)
        edit.setReadOnly(True)
        edit.setMinimumWidth(current_theme().metrics.type.body * 6)
        edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        return edit

    def _editor(self, f: Field, value: Any) -> QWidget:
        if f.kind == "devices":
            widget = CameraList()
            connected = [os.path.join(self.by_id_dir, n) for n in doctor.find_cameras(self.by_id_dir)]
            widget.set_devices([str(d) for d in value or []], connected)
            self._initial[f.key] = widget.devices()
            widget.changed.connect(self._validate)
            return widget
        if f.kind == "choice":
            widget = QComboBox()
            widget.addItems(f.choices)
            widget.setCurrentText(str(value))
            self._initial[f.key] = widget.currentText()
            widget.currentTextChanged.connect(lambda _t: self._validate())
        else:
            if f.kind == "int":
                widget = QSpinBox()
            else:
                widget = QDoubleSpinBox()
                widget.setDecimals(max(_decimals(f.step), _decimals(value)))
            # A file value outside the window's limits is shown as it is, never silently clamped.
            widget.setRange(type(value)(min(f.minimum, value)), type(value)(max(f.maximum, value)))
            widget.setSingleStep(type(value)(f.step))
            widget.setValue(value)
            widget.setKeyboardTracking(True)
            widget.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
            self._initial[f.key] = widget.value()
            widget.valueChanged.connect(lambda _v: self._validate())
            if check_value(f, value):
                limits = f"{f.minimum:g} to {f.maximum:g}"
                self._notes[f.key] = (
                    f"The file's value is outside {limits}; the window can't save such a value."
                )
        widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        widget.installEventFilter(self._wheel)
        return widget

    # ------------------------------------------------------------ values

    def _value(self, key: str) -> Any:
        editor = self.rows[key].editor
        if isinstance(editor, CameraList):
            return editor.devices()
        if isinstance(editor, QComboBox):
            return editor.currentText()
        if isinstance(editor, QDoubleSpinBox):
            digits = editor.decimals()
            value = round(editor.value(), digits)
            return int(value) if digits == 0 else value
        return editor.value()

    def changes(self) -> dict[str, Any]:
        return {
            key: self._value(key)
            for key, start in self._initial.items()
            if self._value(key) != (round(start, 4) if isinstance(start, float) else start)
        }

    def _validate(self) -> None:
        changes = self.changes() if self.current is not None else {}
        errors = {}
        for f in FIELDS:
            if f.key in changes and (problem := check_value(f, changes[f.key])):
                errors[f.key] = problem
        if changes and not errors:
            errors = self._whole_check(changes)
        self._errors = errors
        for key, row in self.rows.items():
            row.set_error(errors.get(key, "" if key in changes else self._notes.get(key, "")))
        for i in range(self.tabs.count()):
            tab = TABS[i]
            bad = any(f.tab == tab and f.key in errors for f in FIELDS)
            self.tabs.setTabText(i, f"{tab} ✕" if bad else tab)
        if errors.get(""):
            self._set_banner(errors[""], "error")
        elif not self._saving and self.banner.property("kind") == "check":
            self._set_banner("")
        if errors.get(""):
            self.banner.setProperty("kind", "check")
        self._enable()

    def _whole_check(self, changes: dict[str, Any]) -> dict[str, str]:
        """The checks between settings, shown beside the setting they are about."""
        try:
            parse_config(merged(self.current.data, changes))
        except Exception as e:
            text = str(e)
            if "pitch_min must be less" in text:
                key = "face.pitch_min" if "face.pitch_min" in changes else "face.pitch_max"
                return {key: "The chin up limit must be below the chin down limit."}
            if "no_face_abort_seconds" in text:
                key = (
                    "general.no_face_abort_seconds"
                    if "general.no_face_abort_seconds" in changes
                    else "general.timeout_seconds"
                )
                return {key: "“Give up if no face” can't be longer than the time limit."}
            return {next((k for k in changes if k in text), ""): text}
        return {}

    def revert(self) -> None:
        self._set_banner("")
        self._build()

    def _enable(self) -> None:
        dirty = self.current is not None and bool(self.changes())
        idle = not (self._busy or self._saving)
        self.save_button.setEnabled(dirty and idle and not self._errors)
        self.revert_button.setEnabled(dirty and idle)
        self.reload_button.setEnabled(idle)
        self.tabs.setEnabled(not self._saving)  # the reload after saving would drop newer edits
        self.save_button.setText("Saving…" if self._saving else "Save")

    def _set_banner(self, text: str, role: str = "caption") -> None:
        self.banner.setProperty("kind", "")
        self.banner.setProperty("role", role)
        self.banner.style().unpolish(self.banner)
        self.banner.style().polish(self.banner)
        self.banner.setText(f"✕ {text}" if role == "error" and text else text)
        self.banner.setVisible(bool(text))

    # ------------------------------------------------------------ saving

    def _save(self) -> None:
        changes = self.changes()
        if not changes or self._errors or self.current is None:
            return
        self._saving = True
        self._set_banner("")
        self._enable()
        self.save_requested.emit(changes, self.current.sha256)

    def save_finished(self, error: str) -> None:
        """The helper's answer: reload after success, else keep the edits and say why."""
        self._saving = False
        if not error:
            self.reload()
            self._set_banner("Saved.")
        elif "changed on disk" in error:
            self._set_banner(
                "The file was changed outside this window, so nothing was saved. Press Reload file to see "
                "the new version (your edits here will be dropped).",
                "error",
            )
        else:
            self._set_banner(f"Not saved: {error}", "error")
        self._enable()

    # ------------------------------------------------------------ layout

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._enable()

    def set_scrolling(self, on: bool) -> None:
        self._scrolling = on
        for i in range(self.tabs.count()):
            self.tabs.widget(i).set_scrolling(on)
        self._size_pages()

    def _size_pages(self) -> None:
        """Only the current page decides the height, so a short tab leaves no empty scroll space."""
        for i in range(self.tabs.count()):
            page = self.tabs.widget(i)
            vertical = (
                QSizePolicy.Policy.Preferred if i == self.tabs.currentIndex() else QSizePolicy.Policy.Ignored
            )
            page.setSizePolicy(QSizePolicy.Policy.Preferred, vertical)
            # A stacked layout asks every page for its height at this width; a hidden form has none.
            page.form.setVisible(self._scrolling or i == self.tabs.currentIndex())
            page.updateGeometry()
        self.tabs.updateGeometry()
