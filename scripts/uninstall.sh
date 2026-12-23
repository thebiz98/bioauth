#!/bin/sh
# Remove bioauth. Run as root: sudo ./scripts/uninstall.sh [--purge]
# Disables every PAM hook first. Keeps $ETC and $VARLIB (config, enrolled templates) unless --purge.
set -eu

PREFIX="${PREFIX:-/opt/bioauth}"
ETC="${ETC:-/etc/bioauth}"
VARLIB="${VARLIB:-/var/lib/bioauth}"
BINDIR="${BINDIR:-/usr/local/sbin}"
USERBINDIR="${USERBINDIR:-/usr/local/bin}"
POLKITDIR="${POLKITDIR:-/usr/share/polkit-1/actions}"
APPDIR="${APPDIR:-/usr/local/share/applications}"
NONROOT="${BIOAUTH_INSTALL_ALLOW_NONROOT:-0}"   # testing only

PURGE=0
for arg in "$@"; do
    case "$arg" in
        --purge) PURGE=1 ;;
        -h|--help) echo "usage: uninstall.sh [--purge]"; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

if [ "$NONROOT" != "1" ] && [ "$(id -u)" -ne 0 ]; then
    echo "error: must run as root (sudo ./scripts/uninstall.sh)" >&2
    exit 1
fi

if [ -x "$PREFIX/venv/bin/bioauth" ]; then
    if ! "$PREFIX/venv/bin/bioauth" pam disable --all; then
        echo "error: 'bioauth pam disable --all' failed; nothing was removed." >&2
        echo "Fix the PAM files by hand (see docs/RECOVERY.md), then re-run." >&2
        exit 1
    fi
fi

# The window's files: only the ones that point into this prefix.
while [ "${PREFIX%/}" != "$PREFIX" ]; do PREFIX="${PREFIX%/}"; done
SCRIPT="$PREFIX/venv/bin/bioauth"
POLICY="$POLKITDIR/org.bioauth.gui-helper.policy"
DESKTOP="$APPDIR/org.bioauth.gui.desktop"
if grep -qF ">$SCRIPT<" "$POLICY" 2>/dev/null; then rm -f "$POLICY"; fi
if grep -qxF "Exec=$SCRIPT gui" "$DESKTOP" 2>/dev/null; then rm -f "$DESKTOP"; fi
if [ -L "$USERBINDIR/bioauth" ] && [ "$(readlink "$USERBINDIR/bioauth")" = "$SCRIPT" ]; then
    rm -f "$USERBINDIR/bioauth"
fi

rm -rf "$PREFIX"
if [ -L "$BINDIR/bioauth" ]; then
    rm -f "$BINDIR/bioauth"
fi

if [ "$PURGE" = "1" ]; then
    rm -rf "$ETC" "$VARLIB"
    echo "bioauth removed, including config and enrolled templates"
else
    echo "bioauth removed. Kept $ETC and $VARLIB (re-run with --purge to delete them)."
fi
