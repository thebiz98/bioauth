"""The main window: settings on the left, camera and actions on the right; one column when narrow."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QMainWindow,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from bioauth.cli import doctor, pam_config
from bioauth.core.config import DEFAULT_PATH, Config
from bioauth.gui.camera_view import CameraView
from bioauth.gui.config_panel import ConfigPanel
from bioauth.gui.enroll_panel import EnrollPanel, sentence
from bioauth.gui.flow import Flow
from bioauth.gui.primitives import ConfirmDialog
from bioauth.gui.system_panel import RECOVERY, SystemPanel, read_services
from bioauth.gui.theme import current_theme

NARROW_PX = 900


def _scroll(widget: QWidget | None = None) -> QScrollArea:
    area = QScrollArea()
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    if widget is not None:
        area.setWidget(widget)
    return area


class MainWindow(QMainWindow):
    """Wires the panels to the camera worker and the helper client, which tests replace with fakes."""

    def __init__(
        self,
        worker: Any,
        client: Any,
        *,
        config_path: str = DEFAULT_PATH,
        config_uid: int = 0,
        by_id_dir: str = doctor.BY_ID_DIR,
        pam_dir: str = pam_config.PAM_DIR,
        run_doctor: Callable[..., int] = doctor.run_doctor,
    ) -> None:
        super().__init__()
        self.worker, self.client, self.pam_dir = worker, client, pam_dir
        self.narrow: bool | None = None
        self._switching = False
        app = QApplication.instance()
        self._app_active = app.applicationState() == Qt.ApplicationState.ApplicationActive
        m = current_theme().metrics.spacing
        self.setWindowTitle("bioauth: face unlock")

        self.camera = CameraView()
        self.camera.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.enroll_panel = EnrollPanel()
        self.system = SystemPanel(run_doctor)
        self.config = ConfigPanel(config_path, uid=config_uid, by_id_dir=by_id_dir)
        self.flow = Flow(worker, client, self.camera, self.enroll_panel, self.system.log.add, self)

        self.side = QWidget()
        side = QVBoxLayout(self.side)
        side.setContentsMargins(m.l, m.m, m.l, m.m)
        side.setSpacing(m.m)
        side.addWidget(self.camera)
        side.addWidget(self.enroll_panel)
        side.addWidget(self.system, 1)

        self.stack = QStackedWidget()
        wide = QWidget()
        columns = QHBoxLayout(wide)
        columns.setContentsMargins(0, 0, 0, 0)
        self.side_area = _scroll()
        self._left = QVBoxLayout()
        columns.addLayout(self._left, 5)
        columns.addWidget(self.side_area, 6)
        self.column = QWidget()
        self._column = QVBoxLayout(self.column)
        self._column.setContentsMargins(0, 0, 0, 0)
        self.column_area = _scroll(self.column)
        self.stack.addWidget(wide)
        self.stack.addWidget(self.column_area)
        self.setCentralWidget(self.stack)
        self.setMinimumSize(480, 400)

        self.config.loaded.connect(self._on_config)
        self.config.save_requested.connect(self._save_config)
        self.system.toggle_requested.connect(self._toggle)
        self.flow.changed.connect(self._refresh)
        app.applicationStateChanged.connect(self._on_app_state)

        self._arrange(narrow=False)
        self.config.reload()
        screen = QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(1180, screen.width()), min(820, screen.height()))

    # ------------------------------------------------------------ layout

    def _arrange(self, *, narrow: bool) -> None:
        if narrow == self.narrow:
            return
        self.narrow = narrow
        if narrow:
            self.side_area.takeWidget()
            self._left.removeWidget(self.config)
            self._column.addWidget(self.side)
            self._column.addWidget(self.config)
            self.config.set_scrolling(False)
        else:
            self._column.removeWidget(self.side)
            self._column.removeWidget(self.config)
            self._left.addWidget(self.config)
            self.side_area.setWidget(self.side)
            self.config.set_scrolling(True)
        self.side.show()
        self.config.show()
        self.stack.setCurrentIndex(1 if narrow else 0)

    def resizeEvent(self, event: QEvent) -> None:
        super().resizeEvent(event)
        body = current_theme().metrics.type.body
        width, height = self.width(), self.height()
        self._arrange(narrow=width < max(NARROW_PX, body * 62))
        # 4:3, but leave room below for the buttons.
        column = width if self.narrow else width * 6 // 11
        self.camera.setFixedHeight(max(body * 13, min(column * 3 // 4, height * 46 // 100)))

    # ------------------------------------------------------------ whether the window is in use

    def _on_app_state(self, state: Qt.ApplicationState) -> None:
        self.set_app_active(state == Qt.ApplicationState.ApplicationActive)

    def set_app_active(self, active: bool) -> None:
        self._app_active = active
        self._update_usable()
        if active:
            self._refresh()  # a switch may have been changed from a terminal

    def _update_usable(self) -> None:
        self.flow.set_usable(self._app_active and self.isVisible() and not self.isMinimized())

    def showEvent(self, event: QEvent) -> None:
        super().showEvent(event)
        self._update_usable()

    def hideEvent(self, event: QEvent) -> None:
        super().hideEvent(event)
        self.flow.set_usable(False)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self, "flow"):
            self._update_usable()

    def closeEvent(self, event: QEvent) -> None:
        self.flow.set_usable(False)
        self.flow.shutdown()
        self.worker.stop()
        self.client.shutdown()
        super().closeEvent(event)

    # ------------------------------------------------------------ config

    def _on_config(self, cfg: Config | None) -> None:
        self.flow.set_config(cfg)
        self._refresh()

    def _save_config(self, changes: dict, sha256: str) -> None:
        def done(data: dict | None, error: str) -> None:
            self.config.save_finished("" if data is not None else error)
            if data is None:
                self.system.log.add("error", f"Settings not saved: {error}")
            else:
                self.system.log.add("ok", "Settings saved.")
                self.flow.refresh_status()

        self.client.request("save_config", done, changes=changes, base_sha256=sha256)

    # ------------------------------------------------------------ system card

    def _refresh(self) -> None:
        if not hasattr(self, "system"):
            return
        cfg = self.config.current.cfg if self.config.current is not None else None
        self.config.set_busy(self.flow.busy)
        services = read_services(cfg, self.flow.enrolled, self.pam_dir)
        testing = self.flow.state.startswith("test")
        self.system.set_services(services, busy=self._switching or testing)

    def _toggle(self, service: str, on: bool) -> None:
        if not on:
            self._set_service(service, False)
            return
        dialog = ConfirmDialog("Turn on face unlock?", RECOVERY.format(service=service), "Turn on", self)
        dialog.accepted.connect(lambda: self._set_service(service, True))
        dialog.finished.connect(dialog.deleteLater)
        dialog.open()

    def _set_service(self, service: str, on: bool) -> None:
        def done(data: dict | None, error: str) -> None:
            self._switching = False
            word = "on" if on else "off"
            if data is None:
                self.system.log.add("error", f"Face unlock was not turned {word}: {sentence(error)}")
            else:
                self.system.log.add("ok", f"Face unlock is {word} for {service}.")
                self.flow.refresh_status()
            self._refresh()

        self._switching = True
        self._refresh()
        self.client.request("set_service", done, service=service, enabled=on)
