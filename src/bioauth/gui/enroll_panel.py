"""The face actions under the camera: buttons, what to do now, progress and the result."""

from __future__ import annotations

import re
from collections.abc import Collection

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from bioauth.core.config import FaceCfg
from bioauth.gui.camera_view import below
from bioauth.gui.primitives import (
    DangerButton,
    FlowLayout,
    SecondaryButton,
    StatusPill,
)
from bioauth.gui.theme import current_theme

# key: label, tooltip
ACTIONS = {
    "enroll": ("Enroll", "Record your face for the first time"),
    "add": ("Add samples", "Record more samples, for example with glasses or in other light"),
    "reenroll": ("Re-enroll", "Replace all your saved samples"),
    "test": ("Test unlock", "Check whether your saved face would unlock"),
    "remove": ("Remove", "Delete your saved face samples"),
    "save": ("Save", "Store these samples (asks for your password)"),
    "save_again": ("Save again", "Try storing these samples again"),
    "try_again": ("Try again", "Check the new samples once more"),
    "discard": ("Discard", "Throw the new samples away"),
    "cancel": ("Cancel", "Stop"),
}
_DANGER = ("remove",)


class EnrollPanel(QWidget):
    """Shows what it is told; clicks come out as `action`."""

    action = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        m = current_theme().metrics.spacing
        self.enrollment = QLabel()
        self.enrollment.setWordWrap(True)
        self.unlock = SecondaryButton("Unlock")
        self.unlock.setToolTip("Ask for your password to see what is enrolled")
        self.unlock.clicked.connect(lambda: self.action.emit("unlock"))
        state = QHBoxLayout()
        state.addWidget(self.enrollment, 1)
        state.addWidget(self.unlock)

        bar = QWidget()
        flow = FlowLayout(bar)
        self.buttons = {}
        for key, (label, tip) in ACTIONS.items():
            cls = DangerButton if key in _DANGER else SecondaryButton
            button = cls(label)
            button.setToolTip(tip)
            button.clicked.connect(lambda _checked=False, key=key: self.action.emit(key))
            button.hide()
            flow.addWidget(button)
            self.buttons[key] = button

        self.step = QLabel()
        self.step.setWordWrap(True)
        self.step.setProperty("role", "title")
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setAccessibleName("Samples recorded")
        self.count = QLabel()
        self.count.setProperty("role", "caption")
        progress = QHBoxLayout()
        progress.addWidget(self.progress, 1)
        progress.addWidget(self.count)
        self.pill = StatusPill()
        self.detail = QLabel()
        self.detail.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(m.s)
        layout.addLayout(state)
        layout.addWidget(bar)
        layout.addWidget(self.step)
        layout.addLayout(progress)
        layout.addWidget(self.pill)
        layout.addWidget(self.detail)
        self.set_enrollment("Unlock to see what is enrolled.", unknown=True)
        self.set_step("")
        self.set_progress(None)
        self.set_status("", "")

    def set_enrollment(self, text: str, *, unknown: bool = False) -> None:
        self.enrollment.setText(text)
        self.unlock.setVisible(unknown)

    def set_buttons(
        self, shown: Collection[str], *, enabled: Collection[str] | None = None, primary: str = ""
    ) -> None:
        for key, button in self.buttons.items():
            button.setVisible(key in shown)
            button.setEnabled(enabled is None or key in enabled)
            variant = "primary" if key == primary else "danger" if key in _DANGER else "secondary"
            if button.property("variant") != variant:
                button.setProperty("variant", variant)
                button.style().unpolish(button)
                button.style().polish(button)

    def set_step(self, text: str, detail: str = "") -> None:
        self.step.setText(text)
        self.step.setVisible(bool(text))
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))

    def set_progress(self, done: int | None, total: int = 8) -> None:
        self.progress.setVisible(done is not None)
        self.count.setVisible(done is not None)
        if done is not None:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
            self.count.setText(f"{done} of {total}")

    def set_status(self, kind: str, text: str) -> None:
        self.pill.setVisible(bool(text))
        if text:
            self.pill.set_status(kind, text)


def sentence(text: str) -> str:
    """`text` as shown on its own: a capital and a full stop."""
    text = text.strip()
    if not text:
        return ""
    return text[0].upper() + text[1:] + ("" if text[-1] in ".!?…" else ".")


_REJECTS = {
    "dark": "It was too dark. Turn on more light.",
    "noface": "No face was seen. Look at the camera.",
    "multi": "More than one face was in view.",
    "small": "You were too far away. Move closer.",
    "pose": "Your head was turned too far. Look straight at the camera.",
}


def _live(detail: str) -> float | None:
    found = re.search(r"\blive=(\d+\.\d+)", detail)
    return float(found[1]) if found else None


def summarise(outcome: str, score: float, detail: str, cfg: FaceCfg) -> str:
    """Both checks of a test unlock, e.g. `Match 0.91 ✓ · Liveness 0.61 ✗ (needs 0.95)`."""

    def part(name: str, value: float, needs: float, passed: bool) -> str:
        if passed:
            return f"{name} {value:.2f} ✓"
        # `detail` is already rounded, so a miss by a hair can arrive as exactly `needs`.
        shown = below(value, needs) if value < needs else f"{needs - 0.01:.2f}"
        return f"{name} {shown} ✗ (needs {needs:.2f})"

    text = part("Match", score, cfg.match_threshold, score >= cfg.match_threshold)
    if not cfg.liveness.enabled:
        return text
    live, needs = _live(detail), cfg.liveness.threshold
    if live is None:
        return f"{text} · Liveness not checked"
    passed = outcome == "match" or (live >= needs and "spoof" not in detail)
    return f"{text} · {part('Liveness', live, needs, passed)}"


def explain(outcome: str, detail: str, threshold: float, live_needs: float = 0.95) -> str:
    """One plain sentence for the result of a test unlock (counters as in `FaceModality`)."""
    if outcome == "match":
        return "Face unlock would let you in."
    if outcome == "cancelled":
        return "The test was stopped."
    if detail == "not enrolled":
        return "No face is saved yet. Enroll first."
    if detail.startswith("model changed"):
        return "The face model changed, so you need to enroll again."
    if detail == "camera unavailable":
        return "The camera is busy or missing."
    if detail.startswith("template"):
        return "Your saved samples could not be read."
    if detail.startswith("liveness"):
        return "The photo check could not run."
    if outcome in ("error", "unavailable"):
        return sentence(f"The test could not run ({detail})")
    if "spoof" in detail:
        return "It looked like a photo or a screen. Try with more light on your face."
    counts = {k: int(v) for k, v in re.findall(r"\b([a-z]+)=(\d+)(?![.\d])", detail)}
    if counts.get("frames") == 0:
        return "The camera gave no pictures."
    scored = counts.get("scored", 0)
    worst = max(_REJECTS, key=lambda k: counts.get(k, 0))
    if counts.get(worst, 0) > scored:
        return _REJECTS[worst]
    best = re.search(r"best=(\d+\.\d+)", detail)
    if best and float(best[1]) < threshold:
        return "Your face did not look enough like your saved samples. Adding samples may help."
    live = _live(detail)
    if live is not None and live >= live_needs:
        return "Both checks passed, but too late. Try again."
    if live is not None:
        return "Your face matched, but the photo check did not pass. Try with more light."
    return "Your face matched only briefly. Hold still and try again."
