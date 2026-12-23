#!/bin/sh
# Install bioauth into a root-owned prefix. Run as root: sudo ./scripts/install.sh [--with-fingerprint] [--no-gui]
# Env overrides (mainly for testing): PREFIX, ETC, VARLIB, BINDIR, USERBINDIR, POLKITDIR, APPDIR,
# BIOAUTH_MODELS_DIR, OS_RELEASE.
set -eu
umask 022   # the window runs as a normal user, so what is installed must be readable

PREFIX="${PREFIX:-/opt/bioauth}"
ETC="${ETC:-/etc/bioauth}"
VARLIB="${VARLIB:-/var/lib/bioauth}"
BINDIR="${BINDIR:-/usr/local/sbin}"
USERBINDIR="${USERBINDIR:-/usr/local/bin}"   # on a normal user's PATH, for `bioauth gui`
POLKITDIR="${POLKITDIR:-/usr/share/polkit-1/actions}"
APPDIR="${APPDIR:-/usr/local/share/applications}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NONROOT="${BIOAUTH_INSTALL_ALLOW_NONROOT:-0}"   # testing only: skips the root check and chown

WITH_FP=0
WITH_GUI=1
for arg in "$@"; do
    case "$arg" in
        --with-fingerprint) WITH_FP=1 ;;
        --no-gui) WITH_GUI=0 ;;
        -h|--help) echo "usage: install.sh [--with-fingerprint] [--no-gui]"; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

die() { echo "error: $*" >&2; exit 1; }

if [ "$NONROOT" != "1" ] && [ "$(id -u)" -ne 0 ]; then
    die "must run as root (sudo ./scripts/install.sh)"
fi

# PREFIX ends up in a PAM line, a .desktop Exec line, XML and a sed replacement: allow only plain paths.
while [ "${PREFIX%/}" != "$PREFIX" ]; do PREFIX="${PREFIX%/}"; done
case "$PREFIX" in
    /*) ;;
    *) die "PREFIX must be an absolute path other than /" ;;
esac
case "$PREFIX" in
    *[!A-Za-z0-9/._+-]*) die "PREFIX may only contain letters, digits and / . _ + -" ;;
esac
SCRIPT="$PREFIX/venv/bin/bioauth"
POLICY="$POLKITDIR/org.bioauth.gui-helper.policy"
DESKTOP="$APPDIR/org.bioauth.gui.desktop"

MODELS_SRC="${BIOAUTH_MODELS_DIR:-$ROOT/models}"
OS_RELEASE="${OS_RELEASE:-/etc/os-release}"

# Preflight: collect every missing system dependency, report once, change nothing.
have() { command -v "$1" >/dev/null 2>&1; }
MISSING=""
add_missing() { MISSING="$MISSING
  - $1"; }

if ! have python3; then
    add_missing "python3 (version 3.11 or newer)"
else
    python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1 \
        || add_missing "python3 version 3.11 or newer"
    python3 -c 'import venv, ensurepip' >/dev/null 2>&1 \
        || add_missing "python3 venv module (with ensurepip)"
fi
have sha256sum || add_missing "sha256sum (coreutils)"
have loginctl || add_missing "loginctl (systemd)"

# Models already verified in the checkout need no download tool (read-only check).
# The model list is whatever models.sha256 pins; `sha256sum -c` fails if any listed file is missing,
# so a checkout with only some of the models falls through to the download.
models_ok=0
if [ -f "$MODELS_SRC/models.sha256" ] \
    && have sha256sum \
    && (cd "$MODELS_SRC" && sha256sum -c models.sha256 >/dev/null 2>&1); then
    models_ok=1
fi
if [ "$models_ok" != "1" ] && ! have curl && ! have wget; then
    add_missing "curl or wget (to download the models)"
fi
if [ "$WITH_FP" = "1" ] && ! have fprintd-verify && ! have fprintd-list; then
    add_missing "fprintd (needed for --with-fingerprint)"
fi

if [ -n "$MISSING" ]; then
    DISTRO="$(. "$OS_RELEASE" >/dev/null 2>&1 && echo "${ID:-} ${ID_LIKE:-}")" || DISTRO=""
    echo "error: missing system packages:$MISSING" >&2
    case " $DISTRO " in
        *" debian "*|*" ubuntu "*)
            echo "install them with: sudo apt install python3 python3-venv curl coreutils pamtester (fingerprint: fprintd)" >&2 ;;
        *" fedora "*|*" rhel "*)
            echo "install them with: sudo dnf install python3 curl coreutils pamtester (fingerprint: fprintd)" >&2 ;;
        *" arch "*)
            echo "install them with: sudo pacman -S python curl coreutils (fingerprint: fprintd); pamtester is in the AUR" >&2 ;;
        *)
            echo "install the packages providing: python3 (3.11+, with venv), curl or wget, coreutils, systemd (loginctl), pamtester, fprintd (optional)" >&2 ;;
    esac
    exit 1
fi
have pamtester || echo "warning: pamtester not found; you will not be able to dry-run PAM (see docs/RECOVERY.md)" >&2
if [ "$WITH_GUI" = "1" ] && ! have pkexec; then
    echo "warning: pkexec not found; the window opens, but saving and other protected actions will not work." >&2
    echo "         Install polkit (Debian/Ubuntu: pkexec or policykit-1; Fedora and Arch: polkit)." >&2
fi

# The prefix parent must be root-owned and not group/world-writable.
PARENT="$(dirname "$PREFIX")"
[ -d "$PARENT" ] || die "$PARENT does not exist"
if [ "$NONROOT" != "1" ]; then
    [ "$(stat -c %u "$PARENT")" = "0" ] || die "$PARENT is not owned by root"
fi
case "$(stat -c %A "$PARENT")" in
    ?????w????|????????w?) die "$PARENT is group/world-writable" ;;
esac

mkdir -p "$PREFIX"
chmod 0755 "$PREFIX"

echo "building venv in $PREFIX/venv"
# Venvs embed their path, so build under the final name; keep the old one until the new one works.
# Build from a private copy so pip never writes (root-owned) build/ or *.egg-info into the checkout.
SRC="$(mktemp -d)"
TMPF=""
trap 'rm -rf "$SRC"; [ -z "$TMPF" ] || rm -f "$TMPF"' EXIT INT TERM
cp -R "$ROOT/src" "$ROOT/pyproject.toml" "$ROOT/README.md" "$ROOT/LICENSE" "$SRC/"
find "$SRC" -name '__pycache__' -type d -prune -exec rm -rf {} +
EXTRAS=""
[ "$WITH_FP" = "1" ] && EXTRAS="fingerprint"
[ "$WITH_GUI" = "1" ] && EXTRAS="${EXTRAS:+$EXTRAS,}gui"
SPEC="$SRC${EXTRAS:+[$EXTRAS]}"
rm -rf "$PREFIX/venv.old"
[ -e "$PREFIX/venv" ] && mv "$PREFIX/venv" "$PREFIX/venv.old"
if ! { python3 -m venv "$PREFIX/venv" \
        && "$PREFIX/venv/bin/python" -m pip install --no-cache-dir --quiet "$SPEC"; }; then
    rm -rf "$PREFIX/venv"
    [ -e "$PREFIX/venv.old" ] && mv "$PREFIX/venv.old" "$PREFIX/venv"
    die "venv build failed; previous install (if any) restored"
fi
rm -rf "$PREFIX/venv.old"

# Models: reuse verified local copies if present, else download (fetch_models.sh verifies).
mkdir -p "$PREFIX/models"
cp "$MODELS_SRC/models.sha256" "$PREFIX/models/models.sha256"
if [ "$models_ok" = "1" ]; then
    for name in $(awk '{ sub(/^\*/, "", $2); print $2 }' "$MODELS_SRC/models.sha256"); do
        cp "$MODELS_SRC/$name" "$PREFIX/models/$name"
    done
    echo "models copied from checkout (checksums verified)"
else
    "$ROOT/scripts/fetch_models.sh" "$PREFIX/models"
fi

if [ "$NONROOT" != "1" ]; then
    chown -R root:root "$PREFIX"
fi
chmod -R a+rX,go-w "$PREFIX"

mkdir -p "$VARLIB" "$ETC"
chmod 0700 "$VARLIB"
chmod 0755 "$ETC"
if [ "$NONROOT" != "1" ]; then
    chown root:root "$VARLIB" "$ETC"
fi

mkdir -p "$BINDIR"
ln -sfn "$SCRIPT" "$BINDIR/bioauth"

# The window: polkit action, menu entry and a `bioauth` link on the normal PATH.
ours_link() { [ -L "$1" ] && [ "$(readlink "$1")" = "$SCRIPT" ]; }
# render TEMPLATE DEST: fill in the script path, write next to DEST, then move into place.
render() {
    mkdir -p "$(dirname "$2")"
    TMPF="$(mktemp "$(dirname "$2")/.bioauth.XXXXXX")"
    sed "s|@BIOAUTH@|$SCRIPT|g" "$1" > "$TMPF"
    chmod 0644 "$TMPF"
    [ "$NONROOT" = "1" ] || chown root:root "$TMPF"
    mv -f "$TMPF" "$2"
    TMPF=""
}

GUI_CMD="bioauth gui"
if [ "$WITH_GUI" = "1" ]; then
    render "$ROOT/data/polkit/org.bioauth.gui-helper.policy.in" "$POLICY"
    render "$ROOT/data/org.bioauth.gui.desktop.in" "$DESKTOP"
    if [ "$USERBINDIR" != "$BINDIR" ]; then
        if ours_link "$USERBINDIR/bioauth" || { [ ! -e "$USERBINDIR/bioauth" ] && [ ! -L "$USERBINDIR/bioauth" ]; }; then
            mkdir -p "$USERBINDIR"
            ln -sfn "$SCRIPT" "$USERBINDIR/bioauth"
        else
            echo "warning: $USERBINDIR/bioauth exists and is not this install's link; left alone" >&2
            GUI_CMD="$SCRIPT gui"
        fi
    fi
    if ! QT_QPA_PLATFORM=offscreen "$PREFIX/venv/bin/python" -I -c \
            'from PySide6 import QtCore, QtGui, QtWidgets' >/dev/null 2>&1; then
        echo "warning: PySide6 is installed but cannot be loaded, so the window will not open." >&2
        echo "         A system library is probably missing (Debian/Ubuntu: libegl1 libgl1 libxkbcommon0" >&2
        echo "         libfontconfig1 libdbus-1-3 libxcb-cursor0). Details:" >&2
        echo "         $PREFIX/venv/bin/python -c 'from PySide6 import QtWidgets'" >&2
    fi
else
    # Remove what an earlier install of this prefix added.
    if grep -qF ">$SCRIPT<" "$POLICY" 2>/dev/null; then rm -f "$POLICY"; fi
    if grep -qxF "Exec=$SCRIPT gui" "$DESKTOP" 2>/dev/null; then rm -f "$DESKTOP"; fi
    if [ "$USERBINDIR" != "$BINDIR" ] && ours_link "$USERBINDIR/bioauth"; then rm -f "$USERBINDIR/bioauth"; fi
fi

echo
echo "bioauth installed in $PREFIX"
echo "Next steps:"
echo "  sudo bioauth doctor --write-config   # then review camera order in $ETC/config.toml"
if [ "$WITH_GUI" = "1" ]; then
    cat <<MSG
Then the easy way: run \`$GUI_CMD\` as your normal user (not with sudo), or open
"Face unlock settings" from the application menu. Or on the command line:
MSG
fi
cat <<MSG
  sudo bioauth enroll face
  sudo bioauth test
  sudo bioauth pam enable gdm-password
Keep a root shell or TTY open while testing, and read docs/RECOVERY.md first.
MSG
