# Models

Weights are not stored in git (`models/*.onnx` is ignored). Fetch them with `scripts/fetch_models.sh [DEST_DIR]`,
which downloads from the OpenCV model zoo and verifies the SHA-256 hashes pinned in `models.sha256`.

| File | Model | License |
|------|-------|---------|
| `face_detection_yunet_2023mar.onnx` | YuNet face detector | MIT |
| `face_recognition_sface_2021dec.onnx` | SFace face recognizer | Apache-2.0 |
