"""Mirrored camera preview with face boxes. Boxes arrive in image pixels; all geometry is pure functions."""

from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from bioauth.gui.primitives import SecondaryButton
from bioauth.gui.theme import DARK, current_theme

Rect = tuple[float, float, float, float]  # x, y, width, height
BACKGROUND = "#0c0e12"  # behind video in both themes, so the bright box colours always apply
INK = "#08130b"


@dataclass(frozen=True)
class BoxView:
    x: float
    y: float
    w: float
    h: float
    score: float


@dataclass(frozen=True)
class ViewInfo:
    hint: str = ""
    hold: float = 0.0
    state: str = "idle"  # waiting | holding | captured | multiple | done | idle
    liveness: float | None = None  # latest reading of the photo check, with the score it needs
    needs: float = 0.0
    match: float | None = None  # only known during a test unlock, like `liveness` with the score it needs
    match_needs: float = 0.0


def below(value: float, needs: float) -> str:
    """Two decimals, rounded down when under `needs`, so a near miss never reads as a pass."""
    return f"{math.floor(value * 100 + 1e-9) / 100 if value < needs else value:.2f}"


def fit_rect(image_w: float, image_h: float, width: float, height: float) -> Rect:
    """Largest centred rectangle with the image's aspect ratio inside width x height."""
    if min(image_w, image_h, width, height) <= 0:
        return (0.0, 0.0, 0.0, 0.0)
    scale = min(width / image_w, height / image_h)
    w, h = image_w * scale, image_h * scale
    return ((width - w) / 2, (height - h) / 2, w, h)


def map_box(box: Rect, image_w: float, target: Rect) -> Rect:
    """Image pixels to widget coordinates, mirrored horizontally."""
    x, y, w, h = box
    tx, ty, tw, _ = target
    scale = tw / image_w
    return (tx + (image_w - x - w) * scale, ty + y * scale, w * scale, h * scale)


def smooth(previous: Rect | None, new: Rect, alpha: float = 0.5, jump: float = 0.5) -> Rect:
    """Exponential smoothing; snaps without a previous box or when the centre moved over `jump` box sizes."""
    if previous is None:
        return new
    dx = new[0] + new[2] / 2 - previous[0] - previous[2] / 2
    dy = new[1] + new[3] / 2 - previous[1] - previous[3] / 2
    if math.hypot(dx, dy) > jump * max(previous[2], previous[3]):
        return new
    x, y, w, h = (old + alpha * (value - old) for old, value in zip(previous, new, strict=True))
    return (x, y, w, h)


def place_label(box: Rect, label_w: float, label_h: float, width: float, height: float, gap: float) -> Rect:
    """Above the box, inside its top edge if there is no room, and always within width x height."""
    x, y, _, _ = box
    top = y - label_h - gap
    if top < 0:
        top, x = y + gap, x + gap
    w, h = min(label_w, width), min(label_h, height)
    return (max(0.0, min(x, width - w)), max(0.0, min(top, height - h)), w, h)


def perimeter_points(box: Rect, fraction: float) -> list[tuple[float, float]]:
    """Polyline covering `fraction` of the border, clockwise from the top centre."""
    fraction = max(0.0, min(1.0, fraction))
    if fraction == 0.0:
        return []
    x, y, w, h = box
    corners = [(x + w / 2, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y), (x + w / 2, y)]
    left = fraction * 2 * (w + h)
    points = [corners[0]]
    for (ax, ay), (bx, by) in zip(corners, corners[1:], strict=False):
        length = abs(bx - ax) + abs(by - ay)
        if length >= left:
            t = left / length if length else 0.0
            points.append((ax + (bx - ax) * t, ay + (by - ay) * t))
            break
        points.append((bx, by))
        left -= length
    return points


def _path(*points: tuple[float, float]) -> QPainterPath:
    path = QPainterPath(QPointF(*points[0]))
    for point in points[1:]:
        path.lineTo(QPointF(*point))
    return path


class CameraView(QWidget):
    """Letterboxed preview. Holds only the newest frame, and nothing after `clear`."""

    retry_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image: QImage | None = None
        self._boxes: list[BoxView] = []
        self._info = ViewInfo()
        self._smoothed: Rect | None = None
        self._flash = 0.0
        self._flash_animation = QVariantAnimation(self)
        self._flash_animation.setStartValue(1.0)
        self._flash_animation.setEndValue(0.0)
        self._flash_animation.setDuration(350)
        self._flash_animation.valueChanged.connect(self._set_flash)
        self.setAccessibleName("Camera preview")

        self.message = QLabel()
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setStyleSheet(f"color: {DARK.text};")
        self.retry = SecondaryButton("Retry")
        self.retry.clicked.connect(self.retry_requested)
        layout = QVBoxLayout(self)
        m = current_theme().metrics.spacing
        layout.setContentsMargins(m.l, m.l, m.l, m.l)
        layout.setSpacing(m.m)
        layout.addStretch()
        layout.addWidget(self.message)
        layout.addWidget(self.retry, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch()
        self.clear()

    def set_view(self, image: QImage, boxes: list[BoxView], info: ViewInfo) -> None:
        captured = info.state == "captured" and self._info.state != "captured"
        self._image = image.copy()  # the caller may reuse the buffer under `image`
        self._info = info
        if len(boxes) == 1:
            box = boxes[0]
            self._smoothed = smooth(self._smoothed, (box.x, box.y, box.w, box.h))
            self._boxes = [BoxView(*self._smoothed, box.score)]
        else:
            self._smoothed = None
            self._boxes = list(boxes)
        self.message.hide()
        self.retry.hide()
        if captured:
            self._flash_animation.stop()
            self._flash_animation.start()
        self.setAccessibleDescription(self.label_text())
        self.update()

    def show_message(self, text: str, retry: bool = False) -> None:
        self.clear()
        self.message.setText(text)
        self.message.show()
        self.retry.setVisible(retry)
        self.setAccessibleDescription(text)

    def clear(self) -> None:
        self._image, self._boxes, self._info, self._smoothed = None, [], ViewInfo(), None
        self._flash_animation.stop()
        self._flash = 0.0
        self.message.clear()
        self.message.hide()
        self.retry.hide()
        self.setAccessibleDescription("")
        self.update()

    def label_text(self) -> str:
        """Text of the chip, empty without a face."""
        if not self._boxes:
            return ""
        if self._several():
            return "one face only"
        info = self._info
        if info.match is None:
            parts = [f"Face {self._boxes[0].score:.2f}"]
        else:
            parts = [f"Match {below(info.match, info.match_needs)}"]
        if info.liveness is not None:
            parts.append(f"Liveness {below(info.liveness, info.needs)} (needs {info.needs:.2f})")
        if info.hint:
            parts.append(info.hint)
        return " · ".join(parts)

    def sizeHint(self) -> QSize:
        px = current_theme().metrics.type.body
        return QSize(px * 40, px * 30)

    def minimumSizeHint(self) -> QSize:
        px = current_theme().metrics.type.body
        return QSize(px * 16, px * 12)

    def _several(self) -> bool:
        return len(self._boxes) > 1 or self._info.state == "multiple"

    def _warns(self) -> bool:
        info = self._info
        low_live = info.liveness is not None and info.liveness < info.needs
        low_match = info.match is not None and info.match < info.match_needs
        return self._several() or low_live or low_match

    def _set_flash(self, value: float) -> None:
        self._flash = value
        self.update()

    def paintEvent(self, event: QEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        radius = current_theme().metrics.radius.l
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()), radius, radius)
        painter.setClipPath(clip)
        painter.fillRect(self.rect(), QColor(BACKGROUND))
        if self._image is None or self._image.isNull():
            return
        target = fit_rect(self._image.width(), self._image.height(), self.width(), self.height())
        painter.save()
        painter.translate(self.width(), 0)  # the target is centred, so this mirrors it onto itself
        painter.scale(-1, 1)
        painter.drawImage(QRectF(*target), self._image)
        painter.restore()
        if not self._boxes:
            return
        rects = [map_box((b.x, b.y, b.w, b.h), self._image.width(), target) for b in self._boxes]
        colour = QColor(DARK.warn if self._warns() else DARK.success)
        for rect in rects:
            self._paint_box(painter, rect, colour)
        self._paint_label(painter, max(rects, key=lambda r: r[2] * r[3]), colour)

    def _paint_box(self, painter: QPainter, rect: Rect, colour: QColor) -> None:
        x, y, w, h = rect
        thick = max(3.0, current_theme().metrics.type.body * 0.36)
        arm = min(w, h) * 0.2

        def stroke(path: QPainterPath, shade: QColor, width: float) -> None:
            pen = QPen(shade, width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.strokePath(path, pen)

        if self._flash > 0 and not self._several():
            fill = QColor(colour)
            fill.setAlphaF(0.4 * self._flash)
            painter.fillRect(QRectF(*rect), fill)
        faint = QColor(colour)
        faint.setAlpha(90)
        outline = QPainterPath()
        outline.addRect(QRectF(*rect))
        stroke(outline, faint, 1.5)

        state = self._info.state
        hold = 1.0 if state in ("captured", "done") else self._info.hold if state == "holding" else 0.0
        points = perimeter_points(rect, 0.0 if self._several() else hold)
        if points:
            stroke(_path(*points), colour, thick * 0.8)

        corners = QPainterPath()
        for cx, cy, dx, dy in ((x, y, 1, 1), (x + w, y, -1, 1), (x + w, y + h, -1, -1), (x, y + h, 1, -1)):
            corners.addPath(_path((cx, cy + dy * arm), (cx, cy), (cx + dx * arm, cy)))
        stroke(corners, QColor(0, 0, 0, 130), thick + 2.5)  # keeps the colour readable on bright video
        stroke(corners, colour, thick)

    def _paint_label(self, painter: QPainter, rect: Rect, colour: QColor) -> None:
        metrics = current_theme().metrics
        font = QFont(self.font())
        font.setPixelSize(metrics.type.body)
        font.setWeight(QFont.Weight.DemiBold)
        fm = QFontMetricsF(font)
        pad = metrics.spacing.s
        text = self.label_text()
        chip = place_label(
            rect,
            fm.horizontalAdvance(text) + 2 * pad + 1,
            fm.height() + pad,
            self.width(),
            self.height(),
            metrics.spacing.s,
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colour)
        painter.drawRoundedRect(QRectF(*chip), metrics.radius.s, metrics.radius.s)
        painter.setPen(QColor(INK))
        painter.setFont(font)
        shown = fm.elidedText(text, Qt.TextElideMode.ElideRight, chip[2] - 2 * pad)
        painter.drawText(QRectF(*chip), Qt.AlignmentFlag.AlignCenter, shown)
