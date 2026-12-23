# Models

Weights are not stored in git (`models/*.onnx` is ignored). Fetch them with `scripts/fetch_models.sh [DEST_DIR]`,
which downloads from the OpenCV model zoo and the MiniFASNet release (yakhyo/face-anti-spoofing), and verifies every file against the SHA-256 hashes pinned in `models.sha256` before installing any of them.

| File | Model | License |
|------|-------|---------|
| `face_detection_yunet_2023mar.onnx` | YuNet face detector | MIT |
| `face_recognition_sface_2021dec.onnx` | SFace face recognizer | Apache-2.0 |
| `MiniFASNetV1SE.onnx` | MiniFASNet liveness (anti-spoofing) | Apache-2.0 |
| `MiniFASNetV2.onnx` | MiniFASNet liveness (anti-spoofing) | Apache-2.0 |

The MiniFASNet weights come from minivision-ai/Silent-Face-Anti-Spoofing (ONNX export by yakhyo/face-anti-spoofing).
