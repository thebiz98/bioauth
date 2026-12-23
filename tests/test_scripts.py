import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted([*(ROOT / "scripts").glob("*.sh"), *(ROOT / ".githooks").glob("*")])
needs_sh = pytest.mark.skipif(shutil.which("sh") is None, reason="sh not available")


@needs_sh
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_syntax(script):
    r = subprocess.run(["sh", "-n", str(script)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@needs_sh
@pytest.mark.skipif(os.geteuid() == 0, reason="tests the non-root refusal")
@pytest.mark.parametrize("name", ["install.sh", "uninstall.sh"])
def test_refuses_non_root(name, tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "BIOAUTH_INSTALL_ALLOW_NONROOT"}
    env.update(PREFIX=str(tmp_path / "p"), ETC=str(tmp_path / "e"), VARLIB=str(tmp_path / "v"))
    r = subprocess.run(["sh", str(ROOT / "scripts" / name)], capture_output=True, text=True, env=env)
    assert r.returncode != 0
    assert "root" in r.stderr
    assert not (tmp_path / "p").exists()


@needs_sh
def test_install_rejects_unknown_arg():
    script = str(ROOT / "scripts" / "install.sh")
    r = subprocess.run(["sh", script, "--bogus"], capture_output=True, text=True)
    assert r.returncode == 2


def _pinned():
    return [
        line.split()[1]
        for line in (ROOT / "models" / "models.sha256").read_text().splitlines()
        if line.strip()
    ]


def test_all_models_are_pinned_and_fetched():
    names = _pinned()
    assert {"MiniFASNetV1SE.onnx", "MiniFASNetV2.onnx"} <= set(names)
    fetch = (ROOT / "scripts" / "fetch_models.sh").read_text()
    for n in names:
        assert n in fetch


@needs_sh
def test_fetch_verifies_all_before_installing(tmp_path):
    """A bad hash must stop the script with nothing installed (fake curl, no network)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    curl = bindir / "curl"
    curl.write_text(
        '#!/bin/sh\nwhile [ $# -gt 0 ]; do [ "$1" = "-o" ] && out="$2"; shift; done\necho fake > "$out"\n'
    )
    curl.chmod(0o755)
    dest = tmp_path / "dest"
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}
    r = subprocess.run(
        ["sh", str(ROOT / "scripts" / "fetch_models.sh"), str(dest)], capture_output=True, text=True, env=env
    )
    assert r.returncode != 0
    assert "checksum mismatch" in r.stderr
    assert not dest.exists() or not list(dest.iterdir())


@needs_sh
@pytest.mark.parametrize("have", ["none", "older-two"])
def test_install_incomplete_models_need_download_tool(tmp_path, have):
    """Only the two older models (or none) must not count as a verified set: the installer wants curl/wget."""
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(ROOT / "models" / "models.sha256", models / "models.sha256")
    if have == "older-two":
        for n in ("face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx"):
            (models / n).write_bytes(b"x")
    r = _run_install_preflight(tmp_path, models)
    assert r.returncode != 0
    assert "curl or wget" in r.stdout + r.stderr


@needs_sh
def test_install_preflight_lists_all_missing(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(ROOT / "models" / "models.sha256", models / "models.sha256")
    r = _run_install_preflight(tmp_path, models)
    out = r.stdout + r.stderr
    assert r.returncode != 0
    for item in ("sha256sum", "loginctl", "curl or wget", "apt install"):
        assert item in out
    assert not (tmp_path / "opt" / "bioauth").exists()
    assert not (tmp_path / "etc").exists()


def _run_install_preflight(tmp_path, models, extra=()):
    sh = shutil.which("sh")
    needed = ["python3", "dirname", "cat", "id", "stat", "grep", "mkdir", *extra]
    real = {n: shutil.which(n) for n in needed}
    if sh is None or not all(real.values()):
        pytest.skip("required binaries not available")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, path in real.items():
        (bindir / name).symlink_to(os.path.realpath(path))
    os_release = tmp_path / "os-release"
    os_release.write_text("ID=ubuntu\nID_LIKE=debian\n")
    prefix = tmp_path / "opt" / "bioauth"
    env = {
        "PATH": str(bindir),
        "BIOAUTH_INSTALL_ALLOW_NONROOT": "1",
        "PREFIX": str(prefix),
        "ETC": str(tmp_path / "etc"),
        "VARLIB": str(tmp_path / "var"),
        "BINDIR": str(tmp_path / "sbin"),
        "BIOAUTH_MODELS_DIR": str(models),
        "OS_RELEASE": str(os_release),
    }
    r = subprocess.run(
        [os.path.realpath(sh), str(ROOT / "scripts" / "install.sh")], capture_output=True, text=True, env=env
    )
    return r


@needs_sh
@pytest.mark.parametrize(
    ("case", "needs_download"),
    [("all-four", False), ("one-corrupt", True), ("one-missing", True), ("older-two-only", True)],
)
def test_install_model_set_decides_whether_download_is_needed(tmp_path, case, needs_download):
    """A verified full set needs no curl/wget; any gap or bad hash does."""
    import hashlib

    names = ["face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx"]
    names += ["MiniFASNetV1SE.onnx", "MiniFASNetV2.onnx"]
    models = tmp_path / "models"
    models.mkdir()
    sums = []
    for n in names:
        data = n.encode()
        (models / n).write_bytes(data)
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {n}")
    (models / "models.sha256").write_text("\n".join(sums) + "\n")
    if case == "one-corrupt":
        (models / names[3]).write_bytes(b"tampered")
    elif case == "one-missing":
        (models / names[3]).unlink()
    elif case == "older-two-only":
        (models / names[2]).unlink()
        (models / names[3]).unlink()
    r = _run_install_preflight(tmp_path, models, extra=("sha256sum",))
    out = r.stdout + r.stderr
    assert r.returncode != 0  # loginctl is not on the test PATH
    assert "loginctl" in out
    assert ("curl or wget" in out) is needs_download


# Full runs of install.sh and uninstall.sh: python3, pip, loginctl and pkexec are stubs, everything else
# is real, and every path is under tmp_path. No network, no root.

FAKE_PYTHON3 = """#!/bin/sh
case "$1 $2" in
    "-m venv")
        mkdir -p "$3/bin"
        cat > "$3/bin/python" <<'PY'
#!/bin/sh
case "$*" in
    *"pip install"*) echo "$*" >> "$STUB_LOG"; [ -z "${STUB_PIP_FAILS:-}" ] ;;
    *PySide6*) [ -z "${STUB_NO_QT:-}" ] ;;
esac
PY
        printf '#!/bin/sh\\nexit 0\\n' > "$3/bin/bioauth"
        chmod +x "$3/bin/python" "$3/bin/bioauth" ;;
esac
"""


class Sandbox:
    def __init__(self, tmp_path, pkexec=True, prefix_name="bioauth"):
        import hashlib

        tools = "sh dirname id stat cat grep mkdir chmod mktemp cp find rm mv awk ln sed readlink sha256sum"
        real = {n: shutil.which(n) for n in tools.split()}
        if not all(real.values()):
            pytest.skip("required binaries not available")
        self.bin = tmp_path / "bin"
        self.bin.mkdir()
        for name, path in real.items():
            (self.bin / name).symlink_to(os.path.realpath(path))
        stubs = {"python3": FAKE_PYTHON3, "loginctl": "#!/bin/sh\n", "pamtester": "#!/bin/sh\n"}
        if pkexec:
            stubs["pkexec"] = "#!/bin/sh\n"
        for name, body in stubs.items():
            (self.bin / name).write_text(body)
            (self.bin / name).chmod(0o755)
        models = tmp_path / "models"
        models.mkdir()
        (models / "m.onnx").write_bytes(b"m")
        (models / "models.sha256").write_text(f"{hashlib.sha256(b'm').hexdigest()}  m.onnx\n")
        (tmp_path / "opt").mkdir()
        self.prefix = tmp_path / "opt" / prefix_name
        self.script = f"{self.prefix}/venv/bin/bioauth"
        self.sbin = tmp_path / "sbin" / "bioauth"
        self.link = tmp_path / "userbin" / "bioauth"
        self.policy = tmp_path / "polkit" / "org.bioauth.gui-helper.policy"
        self.desktop = tmp_path / "apps" / "org.bioauth.gui.desktop"
        self.etc, self.var = tmp_path / "etc", tmp_path / "var"
        self.log = tmp_path / "pip.log"
        self.env = {
            "PATH": str(self.bin),
            "BIOAUTH_INSTALL_ALLOW_NONROOT": "1",
            "PREFIX": str(self.prefix),
            "ETC": str(self.etc),
            "VARLIB": str(self.var),
            "BINDIR": str(self.sbin.parent),
            "USERBINDIR": str(self.link.parent),
            "POLKITDIR": str(self.policy.parent),
            "APPDIR": str(self.desktop.parent),
            "BIOAUTH_MODELS_DIR": str(models),
            "STUB_LOG": str(self.log),
        }

    def run(self, script, *args, umask=0o022, **env):
        return subprocess.run(
            [str(self.bin / "sh"), str(ROOT / "scripts" / script), *args],
            capture_output=True,
            text=True,
            env={**self.env, **env},
            umask=umask,
        )

    def install(self, *args, **kw):
        r = self.run("install.sh", *args, **kw)
        assert r.returncode == 0, r.stdout + r.stderr
        return r

    def gui_files(self):
        return [self.policy, self.desktop, self.link]


def _mode(path):
    return path.stat().st_mode & 0o777


@needs_sh
def test_install_default_has_the_window(tmp_path):
    box = Sandbox(tmp_path)
    r = box.install(umask=0o077)  # a strict root umask must not hide the install from the user
    assert box.log.read_text().rstrip().endswith("[gui]")
    assert "warning" not in r.stderr
    assert "`bioauth gui` as your normal user" in r.stdout and "application menu" in r.stdout
    assert os.readlink(box.sbin) == os.readlink(box.link) == box.script
    assert _mode(box.policy) == _mode(box.desktop) == 0o644
    assert _mode(box.policy.parent) == 0o755
    assert _mode(box.prefix / "venv" / "bin" / "bioauth") & 0o555 == 0o555
    assert _mode(box.prefix / "models" / "m.onnx") == 0o644
    assert _mode(box.var) == 0o700
    notes = {n.get("key"): n.text for n in ET.parse(box.policy).getroot().iter("annotate")}
    assert notes["org.freedesktop.policykit.exec.path"] == box.script
    assert "@BIOAUTH@" not in box.policy.read_text()
    entry = box.desktop.read_text().splitlines()
    assert f"Exec={box.script} gui" in entry and "StartupWMClass=org.bioauth.gui" in entry
    assert not list(box.policy.parent.glob(".*")) and not list(box.desktop.parent.glob(".*"))
    if shutil.which("desktop-file-validate"):
        v = subprocess.run(["desktop-file-validate", str(box.desktop)], capture_output=True, text=True)
        assert v.returncode == 0, v.stdout + v.stderr


@needs_sh
@pytest.mark.parametrize(
    ("args", "extras"),
    [
        (("--with-fingerprint",), "[fingerprint,gui]"),
        (("--with-fingerprint", "--no-gui"), "[fingerprint]"),
        (("--no-gui",), ""),
    ],
)
def test_install_extras(tmp_path, args, extras):
    box = Sandbox(tmp_path, pkexec=False)
    (box.bin / "fprintd-list").symlink_to(box.bin / "loginctl")
    r = box.install(*args)
    spec = box.log.read_text().split()[-1]
    assert spec.partition("[")[1] + spec.partition("[")[2] == extras
    gui = "--no-gui" not in args
    assert [p.exists() for p in box.gui_files()] == [gui] * 3
    assert ("pkexec" in r.stderr) is gui  # missing pkexec only matters with the window
    assert ("bioauth gui" in r.stdout) is gui


@needs_sh
def test_install_no_gui_removes_an_earlier_window_but_not_config(tmp_path):
    box = Sandbox(tmp_path)
    box.install()
    (box.etc / "config.toml").write_text("# mine\n")
    (box.var / "alice").mkdir()
    box.install("--no-gui")
    assert not any(p.exists() or p.is_symlink() for p in box.gui_files())
    assert box.sbin.is_symlink()
    assert (box.etc / "config.toml").read_text() == "# mine\n" and (box.var / "alice").is_dir()


@needs_sh
def test_install_warns_when_qt_cannot_load(tmp_path):
    box = Sandbox(tmp_path)
    r = box.install(STUB_NO_QT="1")
    assert "PySide6 is installed but cannot be loaded" in r.stderr
    assert box.policy.exists()


@needs_sh
def test_failed_build_adds_no_window_and_restores_venv(tmp_path):
    box = Sandbox(tmp_path)
    box.install("--no-gui")
    (box.prefix / "venv" / "old-marker").write_text("")
    r = box.run("install.sh", STUB_PIP_FAILS="1")
    assert r.returncode != 0 and "venv build failed" in r.stderr
    assert (box.prefix / "venv" / "old-marker").exists()
    assert not any(p.exists() or p.is_symlink() for p in box.gui_files())


@needs_sh
@pytest.mark.parametrize("name", ["a b", "a&b", "a|b", "a<b", 'a"b', "a%b", "a$b", "a\\b", "a\nb"])
def test_install_refuses_unsafe_prefix(tmp_path, name):
    box = Sandbox(tmp_path, prefix_name=name)
    r = box.run("install.sh")
    assert r.returncode != 0 and "PREFIX" in r.stderr
    assert not box.prefix.exists()


@needs_sh
@pytest.mark.parametrize("prefix", ["relative/dir", "/"])
def test_install_refuses_relative_or_root_prefix(tmp_path, prefix):
    r = Sandbox(tmp_path).run("install.sh", PREFIX=prefix)
    assert r.returncode != 0 and "PREFIX" in r.stderr


@needs_sh
def test_uninstall_removes_the_window(tmp_path):
    box = Sandbox(tmp_path)
    box.install()
    r = box.run("uninstall.sh", PREFIX=f"{box.prefix}/")
    assert r.returncode == 0, r.stderr
    assert not any(p.exists() or p.is_symlink() for p in [*box.gui_files(), box.sbin, box.prefix])
    assert box.etc.is_dir() and box.var.is_dir()


@needs_sh
@pytest.mark.parametrize("script", [("uninstall.sh",), ("install.sh", "--no-gui")], ids=lambda s: s[0])
def test_foreign_files_are_left_alone(tmp_path, script):
    box = Sandbox(tmp_path)
    for p in (box.policy, box.desktop):
        p.parent.mkdir()
        p.write_text("Exec=/usr/bin/other gui\n<annotate>/usr/bin/other</annotate>\n")
    box.link.parent.mkdir()
    box.link.symlink_to("/usr/bin/other")
    r = box.run(*script)
    assert r.returncode == 0, r.stderr
    assert box.policy.exists() and box.desktop.exists()
    assert os.readlink(box.link) == "/usr/bin/other"


@needs_sh
def test_install_does_not_replace_a_foreign_command(tmp_path):
    box = Sandbox(tmp_path)
    box.link.parent.mkdir()
    box.link.write_text("mine")
    r = box.install()
    assert box.link.read_text() == "mine" and "left alone" in r.stderr
    assert f"`{box.script} gui`" in r.stdout


@needs_sh
def test_uninstall_keeps_the_window_if_pam_disable_fails(tmp_path):
    box = Sandbox(tmp_path)
    box.install()
    Path(box.script).write_text("#!/bin/sh\nexit 1\n")
    r = box.run("uninstall.sh")
    assert r.returncode != 0
    assert all(p.exists() for p in box.gui_files())
