from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from bioauth.admin.config_edit import digest  # noqa: E402
from bioauth.admin.fields import FIELDS  # noqa: E402
from bioauth.gui.config_panel import CameraList, ConfigPanel  # noqa: E402
from tests.gui_fakes import System  # noqa: E402


@pytest.fixture
def system(tmp_path):
    return System(tmp_path)


@pytest.fixture
def panel(qapp, system):
    kw = system.kwargs()
    widget = ConfigPanel(kw["config_path"], uid=kw["config_uid"], by_id_dir=kw["by_id_dir"])
    widget.sent = []
    widget.save_requested.connect(lambda c, s: widget.sent.append((c, s)))
    widget.reload()
    widget.resize(500, 700)
    widget.show()
    yield widget
    widget.close()
    widget.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def editor(panel, key):
    return panel.rows[key].editor


def test_every_field_has_a_row_and_locked_ones_cannot_be_edited(panel) -> None:
    assert set(panel.rows) == {f.key for f in FIELDS}
    for f in FIELDS:
        assert editor(panel, f.key).isEnabled() is f.editable, f.key
    assert "config file" in editor(panel, "policy.allow_root").accessibleDescription()
    assert not panel.save_button.isEnabled() and panel.changes() == {}


def test_only_changed_keys_are_sent_with_the_loaded_hash(panel, system) -> None:
    editor(panel, "face.match_threshold").setValue(0.62)
    editor(panel, "general.log_level").setCurrentText("debug")
    editor(panel, "face.min_brightness").setValue(41)
    panel.save_button.click()
    changes = {"face.match_threshold": 0.62, "general.log_level": "debug", "face.min_brightness": 41}
    assert panel.sent == [(changes, digest(system.config.read_bytes()))]
    assert not panel.save_button.isEnabled()  # until the answer
    panel.save_finished("")
    assert "Saved" in panel.banner.text()


def test_changing_back_is_not_a_change(panel) -> None:
    spin = editor(panel, "face.match_threshold")
    spin.setValue(0.6)
    assert panel.revert_button.isEnabled()
    spin.setValue(0.5)
    assert not panel.revert_button.isEnabled() and panel.changes() == {}


def test_cross_field_errors_show_beside_the_field(panel) -> None:
    editor(panel, "general.no_face_abort_seconds").setValue(20)
    row = panel.rows["general.no_face_abort_seconds"]
    assert "time limit" in row.error.text() and not panel.save_button.isEnabled()
    assert "✕" in panel.tabs.tabText(0)
    editor(panel, "general.timeout_seconds").setValue(25)
    assert row.error.text() == "" and panel.save_button.isEnabled()
    editor(panel, "face.pitch_min").setValue(0.8)
    assert "chin down" in panel.rows["face.pitch_min"].error.text()
    panel.revert_button.click()
    assert panel.changes() == {}


def test_value_outside_the_window_limits_is_shown_as_is(panel, system) -> None:
    system.write("[face]\nconsecutive_matches = 1\n")
    panel.reload()
    assert editor(panel, "face.consecutive_matches").value() == 1
    assert "outside" in panel.rows["face.consecutive_matches"].error.text()
    editor(panel, "face.match_threshold").setValue(0.6)
    assert panel.save_button.isEnabled() and set(panel.changes()) == {"face.match_threshold"}


def test_stale_file_offers_reload(panel, system) -> None:
    editor(panel, "face.match_threshold").setValue(0.6)
    panel.save_button.click()
    system.write("[face]\nmatch_threshold = 0.7\n")
    panel.save_finished("the config changed on disk; reload and try again")
    assert "Reload" in panel.banner.text() and panel.changes() == {"face.match_threshold": 0.6}
    panel.reload_button.click()
    assert editor(panel, "face.match_threshold").value() == 0.7 and panel.changes() == {}


def test_other_save_errors_keep_the_edits(panel) -> None:
    editor(panel, "face.match_threshold").setValue(0.6)
    panel.save_button.click()
    panel.save_finished("nope")
    assert "nope" in panel.banner.text() and panel.save_button.isEnabled()


def test_cameras_reorder_add_remove(panel, system) -> None:
    first, second, third = system.cameras
    cameras = editor(panel, "face.camera.devices")
    assert isinstance(cameras, CameraList) and cameras.devices() == [first, second]
    assert cameras.list.item(0).text() == "Example Webcam" and cameras.list.item(0).toolTip() == first
    cameras.down.click()
    assert panel.changes() == {"face.camera.devices": [second, first]}
    cameras.up.click()
    assert panel.changes() == {}
    assert cameras.available.currentData() == third
    cameras.add.click()
    assert cameras.devices() == [first, second, third] and not cameras.add.isEnabled()
    for _ in range(3):
        cameras.remove.click()
    assert "at least one" in panel.rows["face.camera.devices"].error.text()
    assert not panel.save_button.isEnabled()


def wheel(widget) -> None:
    event = QWheelEvent(
        QPointF(5, 5),
        widget.mapToGlobal(QPointF(5, 5)),
        QPoint(),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(widget, event)


@pytest.mark.parametrize("key", ["general.timeout_seconds", "general.log_level"])
def test_wheel_over_an_unfocused_editor_changes_nothing(panel, key) -> None:
    widget = editor(panel, key)
    wheel(widget)
    assert panel.changes() == {} and widget.focusPolicy() == Qt.FocusPolicy.StrongFocus


@pytest.mark.parametrize("breakage", ["missing", "syntax", "mode"])
def test_broken_config(panel, system, breakage) -> None:
    seen = []
    panel.loaded.connect(seen.append)
    if breakage == "missing":
        system.config.unlink()
    elif breakage == "syntax":
        system.write("nope [")
    else:
        system.config.chmod(0o666)
    panel.reload()
    assert seen == [None] and not panel.tabs.isVisible() and not panel.save_button.isVisible()
    assert panel.problem.isVisible() and panel.reload_button.isVisible()
    assert ("--write-config" in panel.problem_text.text()) is (breakage == "missing")


def test_other_camera_type_is_locked(panel, system) -> None:
    system.write('[face.camera]\ntype = "replay"\npath = "/x"\n')
    panel.reload()
    assert not editor(panel, "face.camera.devices").isEnabled()
