"""Start the window: `bioauth gui`, run as the normal user."""

from __future__ import annotations

import os
import signal
import sys
from collections.abc import Callable, Mapping

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication

from bioauth.gui.helper_client import HelperClient
from bioauth.gui.theme import LIGHT, apply_theme
from bioauth.gui.window import MainWindow
from bioauth.gui.worker import CameraWorker

DESKTOP_NAME = "org.bioauth.gui"


def draw_icon(size: int = 128) -> QIcon:
    """A face inside camera corners."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(size / 128, size / 128)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(LIGHT.accent))
    p.drawRoundedRect(QRectF(4, 4, 120, 120), 26, 26)
    pen = QPen(QColor(LIGHT.on_accent), 8)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    for x, y, dx, dy in ((26, 26, 1, 1), (102, 26, -1, 1), (102, 102, -1, -1), (26, 102, 1, -1)):
        p.drawLine(QPointF(x, y), QPointF(x + 18 * dx, y))
        p.drawLine(QPointF(x, y), QPointF(x, y + 18 * dy))
    p.drawPoint(QPointF(50, 54))
    p.drawPoint(QPointF(78, 54))
    p.drawArc(QRectF(46, 56, 36, 30), 200 * 16, 140 * 16)
    p.end()
    return QIcon(pixmap)


def run(
    argv: list[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    geteuid: Callable[[], int] = os.geteuid,
) -> int:
    env = os.environ if env is None else env
    if geteuid() == 0:
        print(
            "error: run `bioauth gui` as your normal user, not as root; it asks for a password when needed",
            file=sys.stderr,
        )
        return 2
    # Qt aborts the process when it can't reach a display, so look first.
    if not any(env.get(k) for k in ("WAYLAND_DISPLAY", "DISPLAY", "QT_QPA_PLATFORM")):
        print("error: no graphical display; start `bioauth gui` from your desktop", file=sys.stderr)
        return 2

    app = QApplication.instance() or QApplication(argv or ["bioauth"])
    app.setApplicationName("bioauth")
    app.setDesktopFileName(DESKTOP_NAME)
    app.setWindowIcon(draw_icon())
    apply_theme(app)

    worker = CameraWorker()
    client = HelperClient()
    window = MainWindow(worker, client)

    previous = signal.signal(signal.SIGINT, lambda *_: window.close())
    wake = QTimer()  # Python only runs signal handlers between Qt events
    wake.timeout.connect(lambda: None)
    wake.start(200)
    try:
        window.show()
        code = app.exec()
    finally:
        signal.signal(signal.SIGINT, previous)
        stopped = worker.stop()
        client.shutdown()
        client.drain()
    if not stopped:
        sys.stderr.flush()
        os._exit(code)  # a hung camera thread: ending the process frees the camera
    return code
