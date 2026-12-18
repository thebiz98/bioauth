import os

import pytest

from bioauth.cli import pam_config as pc

GDM = """#%PAM-1.0
auth    requisite       pam_nologin.so
auth    [success=done ignore=ignore default=bad]        pam_selinux_permit.so
@include common-auth
auth    optional        pam_gnome_keyring.so
@include common-account
"""
SDDM = """#%PAM-1.0
# comment
auth     include        system-login
account  include        system-login
"""
ONLY_AUTH = "auth required pam_unix.so\naccount required pam_unix.so\n"
ENTRY = "/opt/x/bin/bioauth-pam"


@pytest.fixture
def d(tmp_path):
    (tmp_path / "gdm-password").write_text(GDM)
    (tmp_path / "sddm").write_text(SDDM)
    (tmp_path / "other").write_text(ONLY_AUTH)
    (tmp_path / "common-auth").write_text("auth required pam_unix.so\n")
    return tmp_path


def en(d, svc, **kw):
    return pc.enable(svc, pam_dir=d, entry=ENTRY, check_entry=lambda e: None, **kw)


def test_gdm_inserted_before_common_auth(d):
    assert en(d, "gdm-password") is True
    lines = (d / "gdm-password").read_text().splitlines()
    i = lines.index("# >>> bioauth")
    assert lines[i + 1] == f"auth [success=done default=ignore] pam_exec.so quiet {ENTRY}"
    assert lines[i + 2] == "# <<< bioauth"
    assert lines[i + 3] == "@include common-auth"
    assert lines.index("auth    requisite       pam_nologin.so") < i


def test_include_whitespace_tolerant(d):
    (d / "ws").write_text("auth required a.so\n  @include   common-auth  \n")
    en(d, "ws")
    lines = (d / "ws").read_text().splitlines()
    assert lines.index("# >>> bioauth") == 1


def test_sddm_before_first_auth(d):
    en(d, "sddm")
    lines = (d / "sddm").read_text().splitlines()
    assert lines[2] == "# >>> bioauth"
    assert lines[5] == "auth     include        system-login"


def test_only_auth_lines(d):
    en(d, "other")
    assert (d / "other").read_text().startswith("# >>> bioauth")


def test_no_suitable_line(d):
    (d / "empty").write_text("account required a.so\n")
    with pytest.raises(pc.PamConfigError):
        en(d, "empty")


def test_idempotent_and_bak_once(d):
    assert en(d, "gdm-password") is True
    once = (d / "gdm-password").read_bytes()
    assert en(d, "gdm-password") is False
    assert (d / "gdm-password").read_bytes() == once
    assert (d / "gdm-password.bioauth.bak").read_text() == GDM
    pc.disable("gdm-password", pam_dir=d)
    en(d, "gdm-password")
    assert (d / "gdm-password.bioauth.bak").read_text() == GDM


@pytest.mark.parametrize("svc", ["gdm-password", "sddm", "other"])
def test_disable_restores_bytes(d, svc):
    orig = (d / svc).read_bytes()
    en(d, svc)
    assert pc.status(svc, pam_dir=d) is True
    assert pc.disable(svc, pam_dir=d) is True
    assert (d / svc).read_bytes() == orig
    assert pc.status(svc, pam_dir=d) is False
    assert pc.disable(svc, pam_dir=d) is False


def test_no_trailing_newline_roundtrip(d):
    (d / "nonl").write_bytes(b"auth required a.so")
    en(d, "nonl")
    pc.disable("nonl", pam_dir=d)
    assert (d / "nonl").read_bytes() == b"auth required a.so"


def test_mode_preserved(d):
    os.chmod(d / "sddm", 0o640)
    en(d, "sddm")
    assert (d / "sddm").stat().st_mode & 0o777 == 0o640
    pc.disable("sddm", pam_dir=d)
    assert (d / "sddm").stat().st_mode & 0o777 == 0o640
    assert not [p for p in d.iterdir() if p.name.endswith(".tmp")]


@pytest.mark.parametrize(
    "bad", ["common-auth", "common-x", "Bad", "../x", "a/b", "", ".hidden", "x.bioauth.bak"]
)
def test_bad_names(d, bad):
    with pytest.raises(pc.PamConfigError):
        en(d, bad)
    with pytest.raises(pc.PamConfigError):
        pc.disable(bad, pam_dir=d)


def test_symlink_refused(d):
    (d / "link").symlink_to(d / "sddm")
    with pytest.raises(pc.PamConfigError):
        en(d, "link")
    assert (d / "sddm").read_text() == SDDM


def test_missing_file(d):
    with pytest.raises(pc.PamConfigError):
        en(d, "nothere")


@pytest.mark.parametrize(
    "text",
    [
        "# >>> bioauth\nauth required a.so\n",
        "auth required a.so\n# <<< bioauth\n",
        "# <<< bioauth\n# >>> bioauth\nauth a\n",
    ],
)
def test_malformed_markers(d, text):
    (d / "bad").write_text(text)
    with pytest.raises(pc.PamConfigError):
        en(d, "bad")
    with pytest.raises(pc.PamConfigError):
        pc.disable("bad", pam_dir=d)
    assert (d / "bad").read_text() == text


def test_entry_check_failure(d):
    def boom(e):
        raise pc.PamConfigError("nope")

    with pytest.raises(pc.PamConfigError):
        pc.enable("sddm", pam_dir=d, entry=ENTRY, check_entry=boom)
    assert (d / "sddm").read_text() == SDDM
    assert not (d / "sddm.bioauth.bak").exists()


def test_default_entry_check_rejects_nonroot_or_missing(tmp_path):
    with pytest.raises(pc.PamConfigError):
        pc.check_entry_default(str(tmp_path / "missing"))
    f = tmp_path / "e"
    f.write_text("x")
    if os.geteuid() != 0:
        with pytest.raises(pc.PamConfigError):
            pc.check_entry_default(str(f))


def test_relative_entry_refused(d):
    with pytest.raises(pc.PamConfigError):
        pc.enable("sddm", pam_dir=d, entry="bioauth-pam", check_entry=lambda e: None)


def test_list_enabled(d):
    en(d, "sddm")
    assert pc.list_enabled(pam_dir=d) == ["sddm"]
