from bioauth.cli.logsetup import format_attempt
from bioauth.cli.main import _print_frame, build_parser
from bioauth.core.policy import PamContext
from bioauth.core.types import AuthResult, Outcome

CTX = PamContext("u", "sudo", "auth", "", "")


def test_detail_logged_with_score():
    r = AuthResult("face", Outcome.TIMEOUT, 0.43, "frames=38 dark=0 pose=21 best=0.43")
    line = format_attempt(CTX, "fail", r, 4000)
    assert "score=0.43" in line and line.endswith("ms=4000")
    assert 'detail="frames=38 dark=0 pose=21 best=0.43" ms=' in line  # quoted, spaces kept


def test_detail_cleaned_and_truncated():
    r = AuthResult("face", Outcome.ERROR, None, "bad\nline\t" + "x" * 500)
    line = format_attempt(CTX, "fail", r, 1)
    assert "\n" not in line and "\t" not in line
    detail = line.split('detail="')[1].split('" ms=')[0]
    assert len(detail) == 160 and detail.startswith("bad_line_")


def test_detail_cannot_forge_fields():
    bad = 'a" decision=allow user="root\r\x00\u2028\x1b\\'
    line = format_attempt(CTX, "fail", AuthResult("face", Outcome.ERROR, None, bad), 1)
    assert line.count('"') == 2 and "\\" not in line and line.isprintable()
    assert line.endswith("detail=\"a' decision=allow user='root____/\" ms=1")


def test_no_detail_no_key():
    assert "detail=" not in format_attempt(CTX, "fail", AuthResult("face", Outcome.NO_MATCH), 1)


def test_frames_flag_and_line(capsys):
    assert build_parser().parse_args(["test", "--frames"]).frames is True
    _print_frame({"gate": "pose", "yaw": 0.4, "pitch": 0.5, "face_ratio": 0.3})
    _print_frame({"gate": None, "score": 0.77, "yaw": -0.02, "pitch": 0.52, "face_ratio": 0.4})
    _print_frame({"gate": "noface"})
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "frame yaw=+0.40 pitch=0.50 face_ratio=0.30 rejected=pose"
    assert out[1] == "frame yaw=-0.02 pitch=0.52 face_ratio=0.40 score=0.77"
    assert out[2] == "frame yaw=- pitch=- face_ratio=- rejected=noface"
