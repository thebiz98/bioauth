"""The window with a fake worker and helper client: camera ownership, flows and layout."""

from __future__ import annotations

import base64

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QBuffer, QEvent, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from bioauth.core.config import FaceCfg, LivenessCfg  # noqa: E402
from bioauth.gui.camera_view import ViewInfo  # noqa: E402
from bioauth.gui.enroll_panel import explain, summarise  # noqa: E402
from bioauth.gui.window import MainWindow  # noqa: E402
from bioauth.gui.worker import TrialResult  # noqa: E402
from tests.gui_fakes import FakeClient, FakeWorker, System, status  # noqa: E402

VECTORS = [[1.0, 0.0]] * 8


class Rig:
    def __init__(self, qapp, system, size=(1180, 800)) -> None:
        self.qapp, self.system = qapp, system
        self.worker, self.client = FakeWorker(), FakeClient()
        self.window = MainWindow(self.worker, self.client, **system.kwargs())
        self.window.resize(*size)
        self.window.show()
        self.window.set_app_active(True)
        self.flow = self.window.flow
        self.buttons = self.window.enroll_panel.buttons

    def press(self, key: str) -> None:
        assert not self.buttons[key].isHidden() and self.buttons[key].isEnabled(), key
        self.buttons[key].click()

    def shown(self) -> set[str]:
        return {k for k, b in self.buttons.items() if not b.isHidden()}

    def dialog(self) -> QDialog:
        return next(d for d in self.window.findChildren(QDialog) if d.isVisible())

    def switch(self):
        return self.window.system.rows["gdm-password"].switch

    def log(self) -> str:
        return "\n".join(text for _, _, text in self.window.system.log.entries)

    def capture(self) -> None:
        self.press("enroll")
        self.worker.captured.emit(VECTORS, "fake-model")


@pytest.fixture
def system(tmp_path):
    return System(tmp_path)


@pytest.fixture
def make(qapp, system):
    rigs = []

    def _make(**kw) -> Rig:
        rigs.append(Rig(qapp, system, **kw))
        return rigs[-1]

    yield _make
    for r in rigs:
        r.window.close()
        r.window.deleteLater()
    # Destroy them now: leftover widgets would be restyled by every later theme change.
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_camera_runs_only_while_the_window_is_in_use(make) -> None:
    r = make()
    assert r.worker.camera_on
    for leave, back in (
        (lambda: r.window.set_app_active(False), lambda: r.window.set_app_active(True)),
        (r.window.hide, r.window.show),
        (r.window.showMinimized, r.window.showNormal),
    ):
        leave()
        assert not r.worker.camera_on
        assert "off while" in r.window.camera.message.text()
        back()
        assert r.worker.camera_on


def test_app_state_signal_is_followed(make) -> None:
    r = make()
    r.window._on_app_state(Qt.ApplicationState.ApplicationInactive)
    assert not r.worker.camera_on


def test_late_frames_are_not_shown_after_release(make) -> None:
    r = make()
    r.window.set_app_active(False)
    r.worker.view.emit(QImage(4, 4, QImage.Format.Format_RGB888), [], ViewInfo(), None)
    assert r.window.camera.message.text()


def test_unknown_then_enrolled(make) -> None:
    r = make()
    panel = r.window.enroll_panel
    assert "Unlock" in panel.enrollment.text() and r.client.sent == []
    assert r.shown() == {"enroll", "add", "reenroll", "test", "remove"}
    panel.unlock.click()
    r.client.answer("status", status())
    assert panel.enrollment.text() == "Enrolled · 16 samples (8 + 8)" and panel.unlock.isHidden()
    assert not r.buttons["enroll"].isEnabled() and r.buttons["add"].isEnabled()


def test_not_enrolled_makes_enroll_primary(make) -> None:
    r = make()
    r.window.enroll_panel.unlock.click()
    r.client.answer("status", status(False))
    assert r.buttons["enroll"].property("variant") == "primary"
    assert not any(r.buttons[k].isEnabled() for k in ("add", "reenroll", "test", "remove"))
    assert not r.switch().isEnabled()


def test_enroll_check_save(make) -> None:
    r = make()
    r.capture()
    assert r.worker.calls[-1] == "trial" and r.flow.state == "checking"
    r.worker.trial_done.emit(TrialResult(True, 0.9))
    assert r.shown() == {"save", "discard"} and r.client.sent == []
    r.press("save")
    sent = r.client.sent[0]
    assert sent.cmd == "save_samples" and sent.args["mode"] == "add" and len(sent.args["vectors"]) == 8
    r.client.answer("save_samples", {"samples": 8, "batches": [8]})
    assert r.flow.vectors is None and r.client.commands() == ["save_samples", "status"]


def test_vectors_survive_the_password_prompt_and_a_failed_save(make) -> None:
    r = make()
    r.capture()
    r.worker.trial_done.emit(TrialResult(True, 0.9))
    r.press("save")
    r.window.set_app_active(False)  # the prompt has the focus
    assert r.flow.away_timer.isActive() is False
    r.client.answer("save_samples", error="The password prompt was closed.")
    r.window.set_app_active(True)
    assert r.shown() == {"save_again", "discard"} and r.flow.vectors == VECTORS
    r.press("save_again")
    r.client.answer("save_samples", {"samples": 8})
    assert r.flow.state == "idle" and r.flow.vectors is None


def test_failed_check_blocks_saving(make) -> None:
    r = make()
    r.capture()
    r.worker.trial_done.emit(TrialResult(False, 0.2, reason="Your face did not match."))
    assert r.shown() == {"try_again", "discard"}
    r.press("try_again")
    assert r.worker.calls[-1] == "trial" and len(r.worker.trials) == 2
    r.worker.trial_done.emit(TrialResult(False, 0.2, reason="no"))
    r.press("discard")
    assert r.flow.vectors is None and r.client.sent == []


def test_low_liveness_warns_but_can_be_saved(make) -> None:
    r = make()
    r.capture()
    r.worker.trial_done.emit(TrialResult(True, 0.8, "Photo check was low."))
    assert "save" in r.shown() and r.window.enroll_panel.pill.kind == "warn"


def test_leaving_pauses_enrollment_and_cancels_after_a_while(make) -> None:
    r = make()
    r.press("enroll")
    r.window.set_app_active(False)
    assert not r.worker.camera_on and r.flow.away_timer.isActive()
    r.window.set_app_active(True)
    assert r.flow.state == "enrolling" and not r.flow.away_timer.isActive()
    r.window.set_app_active(False)
    r.flow.away_timer.timeout.emit()
    assert r.flow.state == "idle" and "cancel" in r.worker.calls and "10 seconds" in r.log()


def test_reenroll_and_remove_ask_first(make) -> None:
    r = make()
    r.press("reenroll")
    r.dialog().reject()
    assert "enroll" not in r.worker.calls
    r.press("reenroll")
    r.dialog().accept()
    assert r.flow.state == "enrolling" and r.flow.mode == "replace"
    r.press("cancel")
    r.press("remove")
    assert r.dialog().cancel_button.isDefault() and r.client.sent == []
    r.dialog().accept()
    r.client.answer("remove_samples", {})
    assert r.client.commands() == ["remove_samples", "status"]


def test_unlock_test_starts_only_after_the_camera_is_released(make) -> None:
    r = make()
    r.press("test")
    assert r.client.commands() == ["status"] and r.worker.camera_on
    r.window.set_app_active(False)  # password prompt
    r.client.answer("status", status())
    assert r.client.commands() == ["status"] and r.flow.state == "test_auth"
    r.window.set_app_active(True)
    assert r.client.commands() == ["status"] and not r.worker.camera_on
    r.worker.camera_released.emit(r.worker.ticket - 1)  # an older release
    assert r.client.commands() == ["status"]
    r.worker.release()
    assert r.client.commands() == ["status", "test_unlock"] and r.shown() == {"cancel"}

    image = QImage(32, 24, QImage.Format.Format_RGB888)
    image.fill(QColor("#888888"))
    buffer = QBuffer()
    buffer.open(QBuffer.OpenModeFlag.WriteOnly)
    image.save(buffer, "JPG")
    jpeg = base64.b64encode(bytes(buffer.data())).decode()
    r.client.frame.emit({"jpeg": jpeg, "boxes": [[2, 2, 10, 10, 0.9]], "gate": "small"})
    assert r.window.camera.label_text() == "Face 0.90 · move closer"
    seen = {"jpeg": jpeg, "boxes": [[2, 2, 10, 10, 0.9]]}
    r.client.frame.emit({**seen, "gate": "liveness", "score": 0.91, "liveness": 0.61})
    assert r.window.camera.label_text() == "Match 0.91 · Liveness 0.61 (needs 0.95)"
    r.client.frame.emit({**seen, "gate": None, "score": 0.42, "liveness": None})
    assert r.window.camera.label_text() == "Match 0.42 · Liveness 0.61 (needs 0.95)"
    r.client.frame.emit({"jpeg": "!!", "boxes": []})  # ignored

    r.client.answer(
        "test_unlock", {"outcome": "match", "score": 0.71, "detail": "live=0.98", "matched": True}
    )
    assert r.worker.camera_on and r.window.enroll_panel.pill.text().endswith("Would unlock")
    assert "Match 0.71 ✓ · Liveness 0.98 ✓" in r.log()


@pytest.mark.parametrize(
    "outcome,score,detail,text",
    [
        ("no_match", 0.91, "spoof suspected live=0.61", "Match 0.91 ✓ · Liveness 0.61 ✗ (needs 0.95)"),
        ("no_match", 0.91, "spoof suspected live=0.95", "Match 0.91 ✓ · Liveness 0.94 ✗ (needs 0.95)"),
        ("timeout", 0.499, "best=0.50 live=-", "Match 0.49 ✗ (needs 0.50) · Liveness not checked"),
        ("timeout", 0.8, "best=0.80 live=0.97", "Match 0.80 ✓ · Liveness 0.97 ✓"),
    ],
)
def test_both_checks_are_summarised(outcome, score, detail, text) -> None:
    assert summarise(outcome, score, detail, FaceCfg()) == text


def test_summary_without_liveness() -> None:
    cfg = FaceCfg(liveness=LivenessCfg(enabled=False))
    assert summarise("match", 0.7, "best=0.70", cfg) == "Match 0.70 ✓"


def test_leaving_cancels_a_test_and_waits_for_the_helper(make) -> None:
    r = make()
    r.press("test")
    r.client.answer("status", status())
    r.worker.release()
    r.window.set_app_active(False)
    assert r.client.commands()[-1] == "cancel"
    r.window.set_app_active(True)
    assert not r.worker.camera_on  # the helper still has it
    r.client.answer("test_unlock", {"outcome": "cancelled", "score": None, "detail": "", "matched": False})
    assert r.flow.state == "idle" and r.worker.camera_on


def test_focus_returning_during_the_prompt_does_not_start_the_test(make) -> None:
    r = make()
    r.press("test")
    r.window.set_app_active(False)
    r.window.set_app_active(True)
    assert r.client.commands() == ["status"] and r.worker.camera_on


def test_dismissed_prompt_ends_the_test(make) -> None:
    r = make()
    r.press("test")
    r.client.answer("status", error="The password prompt was closed.")
    assert r.flow.state == "idle" and "not run" in r.log() and "stop" not in r.worker.calls


@pytest.mark.parametrize(
    "outcome,detail,word",
    [
        ("timeout", "frames=38 dark=0 noface=2 multi=0 small=30 pose=3 scored=3 best=0.43", "too far"),
        ("timeout", "frames=20 dark=19 noface=0 multi=0 small=0 pose=0 scored=1 best=0.60", "too dark"),
        ("no_match", "no face frames=9 dark=0 noface=9 multi=0 small=0 pose=0 scored=0 best=-", "No face"),
        ("timeout", "frames=30 dark=0 noface=0 multi=0 small=0 pose=2 scored=28 best=0.41", "enough like"),
        ("no_match", "spoof suspected frames=30 scored=30 best=0.80 live=0.10", "photo"),
        ("timeout", "frames=30 scored=30 best=0.80 live=0.40", "photo check"),
        ("timeout", "frames=30 scored=30 best=0.80 live=0.97", "too late"),
        ("timeout", "frames=0 best=-", "no pictures"),
        ("unavailable", "not enrolled", "Enroll"),
        ("unavailable", "camera unavailable", "busy"),
        ("error", "RuntimeError", "RuntimeError"),
    ],
)
def test_reasons_are_plain_words(outcome, detail, word) -> None:
    assert word in explain(outcome, detail, 0.5)


def test_enabling_needs_confirmation_and_the_switch_follows_the_result(make, system) -> None:
    r = make()
    r.switch().click()
    assert not r.switch().isChecked() and r.client.sent == []
    assert "pam disable --all" in r.dialog().text.text()
    r.dialog().reject()
    assert r.client.sent == []
    r.switch().click()
    r.dialog().accept()
    assert r.client.sent[0].args == {"service": "gdm-password", "enabled": True}
    assert not r.switch().isChecked() and not r.switch().isEnabled()
    r.client.answer("set_service", error="enroll your face first")
    assert not r.switch().isChecked() and r.switch().isEnabled() and "not turned on" in r.log()

    r.switch().click()
    r.dialog().accept()
    pam = system.pam / "gdm-password"
    pam.write_text("# >>> bioauth\nauth x\n# <<< bioauth\n" + pam.read_text())
    r.client.answer("set_service", {"enabled": True, "changed": True})
    assert r.switch().isChecked()
    r.switch().click()  # off asks nothing
    assert r.client.sent[-2 if r.client.sent[-1].cmd == "status" else -1].args["enabled"] is False


def test_service_without_lockscreen_rule_cannot_be_enabled(make, system) -> None:
    system.write('[policy.services]\ngdm-password = "allow"\n')
    r = make()
    assert not r.switch().isEnabled()
    assert "lockscreen_only" in r.window.system.rows["gdm-password"].note.text()


def test_broken_config_keeps_the_system_card_working(make, system) -> None:
    pam = system.pam / "gdm-password"
    pam.write_text("# >>> bioauth\nauth x\n# <<< bioauth\n" + pam.read_text())
    system.write("nope [")
    r = make()
    assert not r.worker.camera_on and r.shown() == set()
    assert r.switch().isChecked() and r.switch().isEnabled()
    r.switch().click()
    assert r.client.sent[0].args == {"service": "gdm-password", "enabled": False}
    r.window.system.doctor_button.click()
    r.window.system.doctor.thread.join(5)
    r.qapp.processEvents()
    assert "checksum OK" in r.log()


def test_save_config_goes_through_the_helper(make) -> None:
    r = make()
    r.window.config.rows["face.match_threshold"].editor.setValue(0.6)
    r.window.config.save_button.click()
    assert r.client.sent[0].cmd == "save_config"
    assert r.client.sent[0].args["changes"] == {"face.match_threshold": 0.6}
    r.client.answer("save_config", {"sha256": "x"})
    assert "Settings saved" in r.log() and r.worker.calls.count("config") == 2 and r.worker.camera_on


def test_settings_cannot_be_saved_while_enrolling(make) -> None:
    r = make()
    r.window.config.rows["face.match_threshold"].editor.setValue(0.6)
    r.press("enroll")
    assert not r.window.config.save_button.isEnabled() and not r.window.config.reload_button.isEnabled()
    r.press("cancel")
    assert r.window.config.save_button.isEnabled()


def test_close_while_enrolling(make) -> None:
    r = make()
    r.press("enroll")
    r.window.close()
    assert "quit" in r.worker.calls and r.client.closed and not r.worker.camera_on
    assert not r.flow.away_timer.isActive()


def test_camera_error_offers_retry(make) -> None:
    r = make()
    r.worker.camera_error.emit("The camera is busy.")
    assert not r.window.camera.retry.isHidden() and "busy" in r.window.camera.message.text()
    r.window.set_app_active(False)
    r.window.set_app_active(True)
    assert r.worker.calls.count("start") == 1
    r.window.camera.retry.click()
    assert r.worker.camera_on


@pytest.mark.parametrize("size,narrow", [((1180, 800), False), ((800, 600), True), ((520, 600), True)])
def test_layout(make, qapp, size, narrow) -> None:
    r = make(size=size)
    qapp.processEvents()
    w = r.window
    assert w.narrow is narrow and w.stack.currentIndex() == int(narrow)
    camera_y = w.camera.mapTo(w, w.camera.rect().topLeft())
    config = w.config.mapTo(w, w.config.rect().topLeft())
    if narrow:
        assert camera_y.y() < config.y()
        assert w.column_area.horizontalScrollBar().maximum() == 0
        assert w.column.minimumSizeHint().width() <= w.column_area.viewport().width()
    else:
        assert config.x() < camera_y.x()
    w.resize(1180, 800)
    w.resize(800, 600)
    w.resize(1180, 800)
    assert not w.narrow and w.camera.isVisible() and w.config.isVisible()


def test_nothing_in_the_system_card_is_squashed_when_narrow(make):
    r = make(size=(800, 600))
    QApplication.processEvents()
    assert r.window.narrow
    card = r.window.system
    row = card.rows["gdm-password"]
    for widget in (row.switch, card.doctor_button):
        assert widget.height() >= widget.sizeHint().height()
    assert row.label.height() >= row.label.heightForWidth(row.label.width())
    assert card.log.height() >= card.log.minimumSizeHint().height()
