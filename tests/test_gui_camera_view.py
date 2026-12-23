from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QColor, QImage  # noqa: E402

from bioauth.gui.camera_view import (  # noqa: E402
    BoxView,
    CameraView,
    ViewInfo,
    fit_rect,
    map_box,
    perimeter_points,
    place_label,
    smooth,
)
from bioauth.gui.theme import DARK  # noqa: E402


def test_fit_rect_letterboxes() -> None:
    assert fit_rect(640, 480, 800, 480) == (80, 0, 640, 480)
    assert fit_rect(640, 480, 320, 480) == (0, 120, 320, 240)
    assert fit_rect(0, 480, 320, 480) == (0, 0, 0, 0)


def test_map_box_mirrors_horizontally_only() -> None:
    assert map_box((10, 20, 100, 50), 640, (80, 0, 640, 480)) == (610, 20, 100, 50)
    assert map_box((10, 20, 100, 50), 640, (0, 120, 320, 240)) == (265, 130, 50, 25)


def test_smooth() -> None:
    old = (100.0, 100.0, 100.0, 100.0)
    assert smooth(None, old) == old
    assert smooth(old, (110, 100, 100, 100)) == (105, 100, 100, 100)
    assert smooth(old, (400, 100, 100, 100)) == (400, 100, 100, 100)


@pytest.mark.parametrize("box", [(50, 100, 80, 80), (50, 2, 80, 80), (-30, -30, 50, 50), (300, 230, 90, 90)])
def test_label_stays_inside_the_widget(box) -> None:
    x, y, w, h = place_label(box, 150, 20, 320, 240, 4)
    assert x >= 0 and y >= 0 and x + w <= 320 and y + h <= 240


def test_label_goes_above_or_inside() -> None:
    assert place_label((50, 100, 80, 80), 60, 20, 320, 240, 4)[1] == 76
    assert place_label((50, 2, 80, 80), 60, 20, 320, 240, 4)[1] == 6
    assert place_label((0, 100, 80, 80), 500, 20, 320, 240, 4)[2] == 320


def test_perimeter_points() -> None:
    box = (0, 0, 100, 50)
    assert perimeter_points(box, 0) == []
    assert perimeter_points(box, 0.25) == [(50, 0), (100, 0), (100, 25)]
    full = perimeter_points(box, 2)
    assert full[0] == full[-1] == (50, 0) and len(full) == 6


def frame(width: int = 400, height: int = 300) -> QImage:
    image = QImage(width, height, QImage.Format.Format_RGB888)
    image.fill(QColor("#808080"))
    return image


@pytest.fixture
def view(qapp):
    widget = CameraView()
    widget.resize(400, 300)
    widget.show()
    yield widget
    widget.close()


def pixels(view: CameraView, colour: str) -> list[tuple[int, int]]:
    """Positions (logical pixels, every second one) close to `colour`."""
    shot = view.grab().toImage()
    ratio = shot.devicePixelRatio()
    want = QColor(colour)

    def close(x: int, y: int) -> bool:
        got = shot.pixelColor(int(x * ratio), int(y * ratio))
        return all(abs(a - b) < 12 for a, b in zip(got.getRgb()[:3], want.getRgb()[:3], strict=True))

    return [(x, y) for x in range(0, view.width(), 2) for y in range(0, view.height(), 2) if close(x, y)]


def test_green_box_is_drawn_at_the_mirrored_place(view) -> None:
    view.set_view(frame(), [BoxView(20, 80, 100, 120, 0.93)], ViewInfo("hold still", 0.6, "holding"))
    green = pixels(view, DARK.success)
    assert green
    on_box = [(x, y) for x, y in green if y >= 80]  # below the chip, which may stick out to the left
    assert min(x for x, _ in on_box) >= 274 and max(x for x, _ in on_box) <= 386  # 400 - 20 - 100 = 280
    assert not pixels(view, DARK.warn)
    assert view.label_text() == "Face 0.93 · hold still"
    assert view.accessibleDescription() == view.label_text()


def test_image_is_mirrored(view) -> None:
    image = frame()
    for x in range(40):
        for y in range(300):
            image.setPixelColor(x, y, QColor("#ff0000"))
    view.set_view(image, [], ViewInfo())
    red = pixels(view, "#ff0000")
    assert red and min(x for x, _ in red) >= 358


def test_two_faces_are_amber(view) -> None:
    boxes = [BoxView(20, 80, 100, 120, 0.9), BoxView(250, 80, 100, 120, 0.8)]
    view.set_view(frame(), boxes, ViewInfo("hold still", 0.5, "multiple"))
    assert pixels(view, DARK.warn) and not pixels(view, DARK.success)
    assert view.label_text() == "one face only"


def test_no_box_without_faces_and_clear_drops_the_image(view) -> None:
    view.set_view(frame(), [], ViewInfo("look at the camera", 0.0, "waiting"))
    assert not pixels(view, DARK.success) and not pixels(view, DARK.warn)
    assert pixels(view, "#808080")
    view.clear()
    assert view._image is None and not pixels(view, "#808080")


def test_keeps_its_own_copy_of_the_frame(view) -> None:
    buffer = bytearray([128]) * (40 * 30 * 3)
    image = QImage(buffer, 40, 30, 120, QImage.Format.Format_RGB888)
    view.set_view(image, [], ViewInfo())
    buffer[:] = bytes(len(buffer))
    assert pixels(view, "#808080")


def test_smoothing_resets_after_the_face_was_absent(view) -> None:
    info = ViewInfo(state="waiting")
    view.set_view(frame(), [BoxView(100, 100, 100, 100, 0.9)], info)
    view.set_view(frame(), [BoxView(120, 100, 100, 100, 0.9)], info)
    assert view._boxes[0].x == 110
    view.set_view(frame(), [], info)
    view.set_view(frame(), [BoxView(130, 100, 100, 100, 0.9)], info)
    assert view._boxes[0].x == 130


def test_flash_only_on_the_change_to_captured(view) -> None:
    box = [BoxView(100, 100, 100, 100, 0.9)]
    view.set_view(frame(), box, ViewInfo(state="captured"))
    running = view._flash_animation.State.Running
    assert view._flash_animation.state() == running
    view._flash_animation.stop()
    view.set_view(frame(), box, ViewInfo(state="captured"))
    assert view._flash_animation.state() != running


def test_message_and_retry(view) -> None:
    asked: list[bool] = []
    view.retry_requested.connect(lambda: asked.append(True))
    view.set_view(frame(), [], ViewInfo())
    view.show_message("Camera is busy", retry=True)
    assert view.retry.isVisible() and view.message.text() == "Camera is busy" and view._image is None
    view.retry.click()
    assert asked == [True]
    view.set_view(frame(), [], ViewInfo())
    assert not view.retry.isVisible() and not view.message.isVisible()


def test_label_shows_the_liveness_reading(view) -> None:
    box = [BoxView(100, 100, 100, 100, 0.9)]

    def label(live: float | None, hint: str = "") -> str:
        view.set_view(frame(), box, ViewInfo(hint, liveness=live, needs=0.95))
        return view.label_text()

    assert label(None) == "Face 0.90" and not view._warns()
    assert label(0.97) == "Face 0.90 · Liveness 0.97 (needs 0.95)" and not view._warns()
    assert label(0.949) == "Face 0.90 · Liveness 0.94 (needs 0.95)"  # never looks like a pass
    assert view._warns()
    assert label(None, "move closer") == "Face 0.90 · move closer"
