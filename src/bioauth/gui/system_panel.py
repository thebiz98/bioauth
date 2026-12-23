"""The system card: the face-unlock switches, doctor and the message log."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from bioauth.cli import doctor, pam_config
from bioauth.core.config import Config
from bioauth.core.errors import BioauthError
from bioauth.gui.primitives import Caption, Card, MessageLog, SecondaryButton, Switch
from bioauth.gui.theme import current_theme

# Short form of docs/RECOVERY.md.
RECOVERY = """Your password keeps working: face unlock is only an extra way in.

Until you have tried it, keep a root shell open in a terminal:
    sudo -i

If you cannot log in:
1. Press Ctrl+Alt+F3 and log in with your password.
2. Run: sudo bioauth pam disable --all
3. Return with Ctrl+Alt+F1 or F2.

If that is not possible, start "recovery mode" from the GRUB menu (Advanced options) and restore this file:
/etc/pam.d/{service}.bioauth.bak"""


@dataclass(frozen=True)
class Service:
    """A login screen found on this system. `blocked` says why it can't be switched on."""

    name: str
    enabled: bool | None  # None: the PAM file could not be read
    rule: str | None
    blocked: str = ""


def read_services(cfg: Config | None, enrolled: bool | None, pam_dir: str) -> list[Service]:
    """State of every display-manager service, read without root."""
    out = []
    for name in doctor.find_display_managers(pam_dir):
        rule = cfg.policy.services.get(name) if cfg is not None else None
        try:
            enabled = pam_config.status(name, pam_dir=pam_dir)
        except (BioauthError, OSError):
            enabled = None
        if enabled is None:
            blocked = "Its PAM file can't be read or was changed by hand."
        elif cfg is None:
            blocked = "Needs a working config file."
        elif rule != "lockscreen_only":
            blocked = f'The config file needs {name} = "lockscreen_only" under [policy.services].'
        elif not cfg.face.enabled:
            blocked = "Face unlock is turned off in the config file."
        elif enrolled is False:
            blocked = "Enroll your face first."
        else:
            blocked = ""
        out.append(Service(name, enabled, rule, blocked))
    return out


class _ServiceRow(QWidget):
    def __init__(self, name: str) -> None:
        super().__init__()
        self.label = QLabel(f"Face unlock on the lock screen ({doctor.DISPLAY_MANAGERS[name]})")
        self.label.setWordWrap(True)
        self.switch = Switch(f"Face unlock for {name}")
        self.note = Caption()
        line = QHBoxLayout()
        line.addWidget(self.label, 1)
        line.addWidget(self.switch, 0, Qt.AlignmentFlag.AlignTop)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(current_theme().metrics.spacing.xs)
        layout.addLayout(line)
        layout.addWidget(self.note)

    def show_state(self, s: Service, busy: bool) -> None:
        self.switch.set_state(bool(s.enabled))
        # Switching off is always allowed.
        self.switch.setEnabled(not busy and s.enabled is not None and (s.enabled or not s.blocked))
        state = {True: "On", False: "Off", None: "Unknown"}[s.enabled]
        rule = "lock screen only" if s.rule == "lockscreen_only" else s.rule
        note = f"{state} · rule: {rule}" if rule else state
        if s.blocked and not s.enabled:
            note += f"\n{s.blocked}"
        self.note.setText(note)
        self.switch.setAccessibleDescription(note)


class DoctorRunner(QObject):
    """`run_doctor` in a thread; the report arrives as one string."""

    done = Signal(str)

    def __init__(self, run: Callable[..., int] = doctor.run_doctor, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._run = run
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        self.thread = threading.Thread(target=self._work, name="doctor", daemon=True)
        self.thread.start()

    def _work(self) -> None:
        lines: list[str] = []
        try:
            self._run(out=lines.append)
        except Exception as e:
            lines.append(f"doctor failed ({type(e).__name__})")
        try:
            self.done.emit("\n".join(lines))
        except RuntimeError:  # the window is already gone
            pass


class SystemPanel(Card):
    toggle_requested = Signal(str, bool)

    def __init__(self, run_doctor: Callable[..., int] = doctor.run_doctor, parent: QWidget | None = None):
        super().__init__("System", parent=parent)
        self.rows: dict[str, _ServiceRow] = {}
        self._rows = QVBoxLayout()
        self._rows.setSpacing(current_theme().metrics.spacing.m)
        self.body.addLayout(self._rows)
        self.none = Caption("No supported login screen found (GDM, SDDM or LightDM).")
        self.add(self.none)
        self.doctor = DoctorRunner(run_doctor, self)
        self.doctor.done.connect(self._report)
        self.doctor_button = SecondaryButton("Run doctor")
        self.doctor_button.setToolTip("Check cameras, models, config and tools")
        self.doctor_button.clicked.connect(self.run_doctor)
        line = QHBoxLayout()
        line.addWidget(self.doctor_button)
        line.addStretch()
        self.body.addLayout(line)
        self.log = MessageLog()
        self.log.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.body.addWidget(Caption("Messages"))
        self.body.addWidget(self.log, 1)

    def set_services(self, services: list[Service], *, busy: bool = False) -> None:
        for name in [n for n in self.rows if n not in {s.name for s in services}]:
            self.rows.pop(name).deleteLater()
        for s in services:
            row = self.rows.get(s.name)
            if row is None:
                row = self.rows[s.name] = _ServiceRow(s.name)
                row.switch.toggle_requested.connect(
                    lambda on, name=s.name: self.toggle_requested.emit(name, on)
                )
                self._rows.addWidget(row)
            row.show_state(s, busy)
        self.none.setVisible(not services)

    def run_doctor(self) -> None:
        self.doctor_button.setEnabled(False)
        self.log.add("info", "Running doctor…")
        self.doctor.start()

    def _report(self, text: str) -> None:
        self.doctor_button.setEnabled(True)
        self.log.add("info", text or "Doctor printed nothing.")
