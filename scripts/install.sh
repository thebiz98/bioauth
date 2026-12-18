#!/bin/sh
# Install bioauth into a root-owned prefix. Run as root: sudo ./scripts/install.sh [--with-fingerprint]
# Env overrides (mainly for testing): PREFIX, ETC, VARLIB, BINDIR.
set -eu

PREFIX="${PREFIX:-/opt/bioauth}"
ETC="${ETC:-/etc/bioauth}"
VARLIB="${VARLIB:-/var/lib/bioauth}"
BINDIR="${BINDIR:-/usr/local/sbin}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NONROOT="${BIOAUTH_INSTALL_ALLOW_NONROOT:-0}"   # testing only: skips the root check and chown

WITH_FP=0
for arg in "$@"; do
    case "$arg" in
        --with-fingerprint) WITH_FP=1 ;;
        -h|--help) echo "usage: install.sh [--with-fingerprint]"; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

die() { echo "error: $*" >&2; exit 1; }

if [ "$NONROOT" != "1" ] && [ "$(id -u)" -ne 0 ]; then
    die "must run as root (sudo ./scripts/install.sh)"
fi

command -v python3 >/dev/null 2>&1 || die "python3 not found"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
    || die "python >= 3.11 is required"
if ! python3 -c 'import venv, ensurepip' >/dev/null 2>&1; then
    echo "python3 venv module missing. On Debian/Ubuntu: apt install python3-venv" >&2
    exit 1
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
trap 'rm -rf "$SRC"' EXIT INT TERM
cp -R "$ROOT/src" "$ROOT/pyproject.toml" "$ROOT/README.md" "$ROOT/LICENSE" "$SRC/"
find "$SRC" -name '__pycache__' -type d -prune -exec rm -rf {} +
SPEC="$SRC"
[ "$WITH_FP" = "1" ] && SPEC="$SRC[fingerprint]"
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
cp "$ROOT/models/models.sha256" "$PREFIX/models/models.sha256"
local_ok=0
if [ -f "$ROOT/models/face_detection_yunet_2023mar.onnx" ] && [ -f "$ROOT/models/face_recognition_sface_2021dec.onnx" ]; then
    if (cd "$ROOT/models" && sha256sum -c models.sha256 >/dev/null 2>&1); then
        local_ok=1
    else
        echo "local models failed checksum, ignoring them" >&2
    fi
fi
if [ "$local_ok" = "1" ]; then
    cp "$ROOT/models/face_detection_yunet_2023mar.onnx" "$ROOT/models/face_recognition_sface_2021dec.onnx" "$PREFIX/models/"
    echo "models copied from checkout (checksums verified)"
else
    "$ROOT/scripts/fetch_models.sh" "$PREFIX/models"
fi

if [ "$NONROOT" != "1" ]; then
    chown -R root:root "$PREFIX"
fi
chmod -R go-w "$PREFIX"

mkdir -p "$VARLIB" "$ETC"
chmod 0700 "$VARLIB"
chmod 0755 "$ETC"
if [ "$NONROOT" != "1" ]; then
    chown root:root "$VARLIB" "$ETC"
fi

mkdir -p "$BINDIR"
ln -sfn "$PREFIX/venv/bin/bioauth" "$BINDIR/bioauth"

cat <<MSG

bioauth installed in $PREFIX
Next steps:
  sudo bioauth doctor --write-config   # then review camera order in $ETC/config.toml
  sudo bioauth enroll face
  sudo bioauth test
  sudo bioauth pam enable gdm-password
Keep a root shell or TTY open while testing, and read docs/RECOVERY.md first.
MSG
