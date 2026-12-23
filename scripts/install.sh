#!/bin/sh
# Install bioauth into a root-owned prefix. Run as root: sudo ./scripts/install.sh [--with-fingerprint]
# Env overrides (mainly for testing): PREFIX, ETC, VARLIB, BINDIR, BIOAUTH_MODELS_DIR, OS_RELEASE.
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
