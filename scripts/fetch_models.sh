#!/bin/sh
# Fetch the face models (OpenCV model zoo, plus the MiniFASNet anti-spoofing models) and verify them
# against models/models.sha256 before installing any of them.
# Usage: fetch_models.sh [DEST_DIR]      (default: /opt/bioauth/models)
set -eu

ZOO="https://github.com/opencv/opencv_zoo/raw/main/models"
# MiniFASNet (Apache-2.0), from minivision-ai/Silent-Face-Anti-Spoofing, ONNX export by yakhyo/face-anti-spoofing
FAS="https://github.com/yakhyo/face-anti-spoofing/releases/download/weights"
# one "name url" pair per line
FILES="face_detection_yunet_2023mar.onnx $ZOO/face_detection_yunet/face_detection_yunet_2023mar.onnx
face_recognition_sface_2021dec.onnx $ZOO/face_recognition_sface/face_recognition_sface_2021dec.onnx
MiniFASNetV1SE.onnx $FAS/MiniFASNetV1SE.onnx
MiniFASNetV2.onnx $FAS/MiniFASNetV2.onnx"

DEST="${1:-/opt/bioauth/models}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SUMS="$ROOT/models/models.sha256"
[ -f "$SUMS" ] || { echo "missing $SUMS" >&2; exit 1; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT INT TERM

fetch() {
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 2 -o "$2" "$1"
    elif command -v wget >/dev/null 2>&1; then
        wget -q -O "$2" "$1"
    else
        echo "need curl or wget" >&2
        return 1
    fi
}

echo "$FILES" | while read -r name url; do
    fetch "$url" "$TMP/$name"
    want="$(awk -v n="$name" '$2 == n || $2 == "*" n { print $1 }' "$SUMS")"
    [ -n "$want" ] || { echo "no pinned hash for $name" >&2; exit 1; }
    got="$(sha256sum "$TMP/$name" | awk '{ print $1 }')"
    if [ "$want" != "$got" ]; then
        echo "checksum mismatch for $name, refusing to install" >&2
        exit 1
    fi
done

mkdir -p "$DEST"
echo "$FILES" | while read -r name url; do
    chmod 0644 "$TMP/$name"
    mv -f "$TMP/$name" "$DEST/$name"
done
echo "models installed in $DEST"
