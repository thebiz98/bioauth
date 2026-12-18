#!/bin/sh
# Remove bioauth. Run as root: sudo ./scripts/uninstall.sh [--purge]
# Disables every PAM hook first. Keeps $ETC and $VARLIB (config, enrolled templates) unless --purge.
set -eu

PREFIX="${PREFIX:-/opt/bioauth}"
ETC="${ETC:-/etc/bioauth}"
VARLIB="${VARLIB:-/var/lib/bioauth}"
BINDIR="${BINDIR:-/usr/local/sbin}"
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
