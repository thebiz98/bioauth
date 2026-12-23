# bioauth — Low-Level Design

Read `docs/HLD.md` first. This document describes modules, types, interfaces and algorithms.

## 1. Repository layout

```
bioauth/
├── .gitignore  .githooks/pre-commit  AGENTS.md  CLAUDE.md
├── README.md  CONTRIBUTING.md  SECURITY.md  LICENSE
├── pyproject.toml            # requires-python >= 3.11
│                             # deps: numpy, opencv-python-headless
│                             # extras: [fingerprint] = jeepney ; [gui] = PySide6-Essentials, tomlkit ; [dev] = pytest, ruff, tomlkit
├── config/config.example.toml
├── docs/HLD.md  docs/LLD.md  docs/RECOVERY.md
├── scripts/install.sh  uninstall.sh  fetch_models.sh
├── data/                     # polkit action and .desktop templates, filled in by install.sh
├── models/models.sha256      # pinned hashes of all four models; weights (*.onnx) are gitignored and fetched
├── models/README.md
├── src/bioauth/
│   ├── core/
│   │   ├── types.py          # dataclasses + enums
│   │   ├── interfaces.py     # all Protocols, in one file
│   │   ├── config.py         # tomllib → typed config, validation
│   │   ├── registry.py       # built-in name → class, or "module:Class"
│   │   ├── orchestrator.py   # parallel run, deadline, cancel
│   │   ├── policy.py         # PolicyGate
│   │   └── errors.py
│   ├── face/
│   │   ├── modality.py       # FaceModality
│   │   ├── enroll.py         # EnrollSession (guided state machine) and the CLI loop
│   │   ├── samples.py        # sample checks, batches and the cap
│   │   ├── matcher.py        # cosine scoring
│   │   ├── pose.py           # head pose and face size from landmarks
│   │   ├── quality.py        # brightness / blur checks
│   │   ├── camera_opencv.py  # OpenCVCamera
│   │   ├── camera_replay.py  # ReplaySource (images/video → frames; tests & demos)
│   │   ├── detector_yunet.py # YuNetDetector (cv2.FaceDetectorYN)
│   │   ├── embedder_sface.py # SFaceEmbedder (cv2.FaceRecognizerSF)
│   │   └── liveness_minifasnet.py # MiniFASNetLiveness (two ONNX nets, cv2.dnn)
│   ├── fingerprint/
│   │   └── fprintd.py        # FprintdModality (D-Bus via jeepney, imported lazily)
│   ├── storage/
│   │   └── file_store.py     # FileTemplateStore
│   ├── admin/                # root side of the window; never imports Qt
│   │   ├── fields.py         # list of config fields: label, help, limits, editable or locked
│   │   ├── config_edit.py    # validated, comment-preserving, atomic config edits (tomlkit)
│   │   ├── protocol.py       # JSON-lines framing with size limits
│   │   └── helper.py         # `bioauth gui-helper` (started by pkexec)
│   ├── gui/                  # `bioauth gui` (PySide6), runs as the user
│   │   ├── theme.py          # tokens, light/dark palettes, stylesheet
│   │   ├── primitives.py     # buttons, labels, cards, status pill, switch, form rows
│   │   ├── camera_view.py    # preview with the face box
│   │   ├── worker.py         # camera thread: preview, enrollment, trial
│   │   ├── helper_client.py  # talks to the helper through QProcess
│   │   ├── config_panel.py  enroll_panel.py  system_panel.py  window.py  app.py
│   └── cli/
│       ├── main.py           # `bioauth` command
│       ├── pam_entry.py      # `bioauth-pam` command
│       ├── doctor.py         # hardware/system detection
│       ├── logsetup.py       # syslog logging
│       └── pam_config.py     # safe editing of /etc/pam.d files
├── tests/
│   ├── fakes.py              # FakeCamera, FakeDetector, FakeEmbedder, FakeLiveness, FakeModality, MemoryStore, FakeClock
│   ├── test_<module>.py      # one file per module (orchestrator, policy, config, registry, face_modality, store,
│   │                         #   pam_config, pam_entry, liveness_minifasnet, doctor, cli, scripts, ...)
│   ├── test_models.py        # opt-in (-m models), needs the downloaded models
│   └── data/private/         # gitignored; real images never go in git
├── .github/workflows/ci.yml  # ruff + pytest (fakes only) on Python 3.11/3.12; shell syntax check and shellcheck
└── local-docs/               # gitignored: maintainer's machine notes
```

## 2. Core types — `core/types.py`

```python
Frame = np.ndarray                      # H x W x 3, BGR, uint8 (sources convert gray/IR to 3 channels)

@dataclass(frozen=True)
class FaceBox:
    x: int; y: int; w: int; h: int
    score: float
    landmarks: np.ndarray               # 5 x 2 (eyes, nose, mouth corners), used for alignment

@dataclass(frozen=True)
class Embedding:
    vector: np.ndarray                  # 1-D float32, L2-normalised
    model_id: str

@dataclass
class FaceTemplateSet:
    user: str
    model_id: str
    embeddings: list[np.ndarray]
    created: datetime
    format_version: int = 1
    batches: list[int]                  # base batch, then added ones; normalised to add up (section 13)

class Outcome(Enum):
    MATCH; NO_MATCH; UNAVAILABLE; TIMEOUT; CANCELLED; ERROR

@dataclass(frozen=True)
class AuthResult:
    modality: str
    outcome: Outcome
    score: float | None = None
    detail: str = ""

@dataclass(frozen=True)
class AuthRequest:
    user: str
    service: str
    deadline: float                     # time.monotonic() value
```

## 3. Interfaces — `core/interfaces.py`

`typing.Protocol` classes, so adapters need no inheritance.

```python
class FrameSource(Protocol):
    def open(self) -> None: ...          # raises DeviceUnavailable
    def read(self) -> Frame | None: ...  # None = transient miss
    def close(self) -> None: ...
# helper: `with opened(source):` context manager in the same module

class FaceDetector(Protocol):
    def detect(self, frame: Frame) -> list[FaceBox]: ...

class FaceEmbedder(Protocol):
    model_id: str                        # e.g. "sface-2021dec"; templates are bound to it
    def embed(self, frame: Frame, face: FaceBox) -> Embedding: ...

class LivenessChecker(Protocol):
    def score(self, samples: Sequence[tuple[Frame, FaceBox]]) -> float: ...   # 1.0 = live, 0.0 = fake

class TemplateStore(Protocol):
    def load(self, user: str) -> FaceTemplateSet | None: ...
    def save(self, tpl: FaceTemplateSet) -> None: ...
    def delete(self, user: str) -> None: ...

class Modality(Protocol):
    name: str
    def is_available(self) -> bool: ...              # cheap: libs/devices present
    def is_enrolled(self, user: str) -> bool: ...
    def authenticate(self, req: AuthRequest, cancel: threading.Event) -> AuthResult: ...
```

Enrollment is **not** part of `Modality`: face enrollment is our own capture loop, while fingerprint enrollment is handed
to fprintd. Each lives in its own module.

**Modality contract:** check `cancel` and `req.deadline` at least once per frame/event. Release devices in `finally`.
Never raise. Convert errors to `AuthResult(outcome=ERROR)`.

## 4. Errors — `core/errors.py`

`BioauthError` (base) → `ConfigError`, `DeviceUnavailable`, `TemplateError`, `PolicyDenied`.
Entry points catch `Exception` as a last resort. Everything maps to exit 1.

## 5. Configuration — `core/config.py`

- Path: `/etc/bioauth/config.toml` (override with `--config` / `BIOAUTH_CONFIG`, only for the CLI. `bioauth-pam`
  always uses the root-owned default and refuses a config that isn't root-owned or is group/world-writable).
- Parsed with `tomllib` into frozen dataclasses: `GeneralCfg`, `PolicyCfg`, `FaceCfg`, `FingerprintCfg`, plus
  `ComponentCfg(type: str, options: dict)` for every pluggable component.
- Validation: unknown keys in any section, or a top-level key other than `general`, `policy`, `face`, `fingerprint`
  → `ConfigError`. Wrong types (including a bool where a number is expected) and out-of-range values → `ConfigError`.
- `[general]`: `timeout_seconds` (4.0, in (0, 30]), `no_face_abort_seconds` (2.0, in (0, `timeout_seconds`]),
  `log_level` (`info`; `debug`, `info`, `warning`, `error`).
- `[policy]`: `mode` (`any`; `any` or `all`), `skip_remote` (true), `allow_root` (false), `require_locked` (true),
  and `[policy.services]` mapping a PAM service to a rule in {`allow`, `lockscreen_only`}. A service not listed is disabled.
- `[face]`: `enabled` (true), `match_threshold` (0.50, in (0, 1)), `consecutive_matches` (2, in [1, 20]),
  `min_brightness` (40, in [0, 255]), `max_yaw` (0.15, in (0, 1]), `pitch_min` (0.35) and `pitch_max` (0.75), each in
  (0, 1) with `pitch_min < pitch_max`, and `min_face_ratio` (0.20, in (0, 1)).
- Components `[face.camera]`, `[face.detector]`, `[face.embedder]`, `[face.store]`, `[face.liveness]` and
  `[fingerprint]` are `ComponentCfg`: `type` plus constructor options. An absent section uses the built-in default
  (`opencv`, `yunet`, `sface`, `file`, `minifasnet`, `fprintd`); a present section must have a string `type`. The
  default camera has no `devices`, so set `devices` in `[face.camera]`. Built-in options: `opencv`: `devices`, `width`
  (640), `height` (480), `warmup_frames` (5), `open_timeout` (1.5), `fourcc` ("MJPG"); `replay`: `path`, `loop`
  (false); `yunet`: `model`, `min_score` (0.8), `nms_threshold` (0.3), `top_k` (50); `sface`: `model`; `file`: `root`
  (`/var/lib/bioauth`); `minifasnet`: `model_v1se`, `model_v2`.
- `[fingerprint]`: `enabled` (false) and, if present, a component (`type`, default `fprintd`).
- `[face.liveness]` (`LivenessCfg`): `enabled` (true), `threshold` (0.95, in (0, 1)), `frames` (5, in [1, 20]),
  `max_failures` (2, in [1, 10]), and a component (`type`, default `minifasnet`, plus options `model_v1se` and
  `model_v2`, default paths under `/opt/bioauth/models`). The section may be absent: liveness is then on with these
  defaults. Only an explicit `enabled = false` turns it off. `type` may be `module:Class`; the other keys are passed
  to its constructor. Other keys without a `type` are an error; with `type = "minifasnet"` missing model paths take
  the defaults.
- Example: see `config/config.example.toml`.

## 6. Registry — `core/registry.py`

```python
BUILTINS = {
  "camera":   {"opencv": "bioauth.face.camera_opencv:OpenCVCamera",
               "replay": "bioauth.face.camera_replay:ReplaySource"},
  "detector": {"yunet":  "bioauth.face.detector_yunet:YuNetDetector"},
  "embedder": {"sface":  "bioauth.face.embedder_sface:SFaceEmbedder"},
  "liveness": {"minifasnet": "bioauth.face.liveness_minifasnet:MiniFASNetLiveness"},
  "store":    {"file":   "bioauth.storage.file_store:FileTemplateStore"},
  "fingerprint": {"fprintd": "bioauth.fingerprint.fprintd:FprintdModality"},
}

def resolve(kind: str, type_str: str) -> type      # builtin name, or "module:Class"
def build(kind: str, cfg: ComponentCfg) -> object  # resolve(...)(**cfg.options); TypeError → ConfigError
def build_modalities(cfg: Config) -> list[Modality]  # the ONLY place that wires concrete classes
```

Built-ins are stored as dotted strings and imported lazily. Face-only installs never import jeepney, and `doctor`
works without OpenCV.

## 7. Orchestrator — `core/orchestrator.py`

```python
def run(modalities: list[Modality], req: AuthRequest, mode: str) -> AuthResult:
    avail = [m for m in modalities if m.is_available() and m.is_enrolled(req.user)]
    if not avail: return AuthResult("orchestrator", UNAVAILABLE)
    cancel = threading.Event()
    with ThreadPoolExecutor(len(avail)) as ex:
        futs = {ex.submit(m.authenticate, req, cancel): m for m in avail}
        try:
            for f in as_completed(futs, timeout=max(0, req.deadline - monotonic()) + GRACE)  # GRACE = 0.5 s:
                r = f.result()
                if mode == "any" and r.outcome is MATCH:     cancel.set(); return r
                if mode == "all" and r.outcome is not MATCH: cancel.set(); return r
        except TimeoutError:
            cancel.set(); return AuthResult("orchestrator", TIMEOUT)
    return (all matched → MATCH) if mode == "all" else NO_MATCH
```
The 0.5 s grace lets a modality return its own TIMEOUT (with its counters and best score) instead of the
orchestrator cutting it off; the orchestrator's own TIMEOUT fires only after deadline + grace, and `run()` never
joins worker threads, so a modality that ignores `cancel` cannot hold it longer. With a single available modality
in "any" mode, its own `AuthResult` (score, detail) is returned unchanged instead of a bare NO_MATCH.

## 8. PolicyGate — `core/policy.py`

```python
@dataclass(frozen=True)
class PamContext: user: str; service: str; pam_type: str; rhost: str; tty: str

def check(ctx: PamContext, cfg: PolicyCfg) -> tuple[bool, str]:
```

Checks run in this order, and the first failure returns `(False, reason)`:
1. `pam_type == "auth"`, and the user name is not empty.
2. The user exists (`pwd.getpwnam`). Root is refused unless `allow_root`.
3. `ctx.service in cfg.services`.
4. `skip_remote` and `rhost` non-empty → deny (any value, even localhost).
5. Rule `lockscreen_only`: `list_sessions()` runs `loginctl list-sessions --json=short --no-pager` and, if that fails
   or does not print a JSON list, `loginctl list-sessions --output=json --no-pager` (newer systemd needs `--json`;
   older releases only know `--output=json`). It finds the user's sessions (matched by uid or name). For each, one `loginctl show-session <id> -p Class -p Type -p Remote -p State -p LockedHint` call must
   show `Class=user`, `State` not `closing`, `Type` in {`x11`, `wayland`, `mir`}, `Remote=no` and, when
   `policy.require_locked` is true (default), `LockedHint=yes`. A session whose `show-session` fails is skipped.
   Reasons: `no graphical session`, `session not locked`, `loginctl unavailable` (neither variant gave JSON, or loginctl failed). Each reason is
   prefixed `lockscreen_only: ` in the decision.
   Anything but a qualifying session → deny. There is no `/run/systemd/users/<uid>` fallback: it cannot tell a graphical
   session from a TTY one. A TTY or SSH login therefore no longer lets the GDM login screen accept a face.
6. Allow.

## 9. Face pipeline

### OpenCVCamera — `face/camera_opencv.py`
`__init__(devices: list[str], width=640, height=480, warmup_frames=5, open_timeout=1.5, fourcc="MJPG")`.
`open()` tries each device in order with `cv2.VideoCapture(path, cv2.CAP_V4L2)`. The first one that delivers a frame
within `open_timeout` wins. If none does → `DeviceUnavailable`. After opening it reads and discards `warmup_frames` frames. Grayscale/IR frames are converted to BGR. `close()` releases the device.
`position` is the 1-based place in `devices` of the open camera (`None` when closed). The log shows it instead of the device path.

### ReplaySource — `face/camera_replay.py`
`__init__(path, loop=False)`. `path` is a directory of images (sorted by name) or a video file; `read()` returns `None` at the end unless `loop`. A missing path or empty folder → `DeviceUnavailable`. For tests and offline evaluation.

### YuNetDetector / SFaceEmbedder
- YuNet: `__init__(model, min_score=0.8, nms_threshold=0.3, top_k=50)`; a missing file is a `ConfigError`. `cv2.FaceDetectorYN.create(model, "", (w, h), score_threshold=min_score, ...)`. Calls `setInputSize` per frame size.
- SFace: `cv2.FaceRecognizerSF.create(model, "")`. `alignCrop(frame, face_row)` → `feature()` → L2-normalise.
  `model_id = "sface-2021dec"`.

### MiniFASNetLiveness — `face/liveness_minifasnet.py`
`__init__(model_v1se, model_v2)`; a missing file is a `ConfigError`. Nets load lazily with `cv2.dnn.readNet`. Per
sample, each net sees a wide crop around the face (V1SE 4.0x, V2 2.7x) resized to 80x80. The "real" probability is the
softmax of the net output; the lower of the two nets is the frame score and `score()` returns the mean over the
samples. Models: MiniFASNetV1SE and MiniFASNetV2 (Apache-2.0; Silent-Face-Anti-Spoofing, ONNX export by
yakhyo/face-anti-spoofing), fetched and hash-checked by `scripts/fetch_models.sh`.

### Matcher — `face/matcher.py`
`best_score(e: Embedding, tpl: FaceTemplateSet) -> float` = max cosine similarity over enrolled vectors.
Config default threshold 0.50 (SFace reference 0.363; stricter, because a head turned away can still score above the reference).

### Pose and size — `face/pose.py` (pure numpy)
YuNet landmark rows: right eye (image left), left eye, nose, right mouth corner, left mouth corner. The eye vector is
oriented left to right, roll is its angle, and all landmarks are rotated about the eye midpoint by minus the roll.
Then `yaw = (nose_x - eye_mid_x) / eye_distance` (gate uses `abs`) and
`pitch = (nose_y - eye_y) / (mouth_y - eye_y)` (mouth_y = mean of the corners). Non-finite, wrong-shaped or
degenerate geometry (eye distance ≈ 0, mouth less than 0.2 eye distances below the eyes) gives `None`, which is
never frontal. `is_frontal(pose, max_yaw, pitch_min, pitch_max)`; `face_ratio(box, frame) = box.w / frame.width`.
This is head pose only, not gaze.

### Quality — `face/quality.py`
`too_dark(frame, min_brightness)` (mean gray), `too_blurry(frame, box, min_var)` (Laplacian variance on the face crop).

### FaceModality.authenticate — `face/modality.py`
```
if liveness enabled but no checker built → ERROR("liveness checker missing")
tpl = store.load(user)
if tpl is None or tpl.model_id != embedder.model_id → UNAVAILABLE("not enrolled" / "model changed, re-enroll")
open camera (DeviceUnavailable → UNAVAILABLE; this also discards warmup_frames)
streak = 0 ; last_face = now
loop while not cancel and now < deadline:
    f = read() ; if None: continue ; if too_dark(f): dark += 1 ; continue       # keeps the streak
    faces = detect(f)
    if len(faces) != 1:
        streak = 0
        if now - last_face > no_face_abort_seconds: return NO_MATCH("no face")
        continue
    last_face = now
    if face_ratio < min_face_ratio:        streak = 0 ; small += 1 ; continue    # size gate
    if not is_frontal(pose(faces[0])):     streak = 0 ; pose += 1  ; continue    # pose gate
    s = best_score(embed(f, faces[0]), tpl)                  # dimension mismatch → ERROR("embedding mismatch")
    best = max(best, s)
    if s >= threshold: streak += 1 ; keep (frame copy, face) in samples (last `liveness.frames`)
    else: streak = 0 ; samples.clear()
    if streak < max(consecutive_matches, liveness.frames): continue      # liveness off: consecutive_matches only
    if liveness off: return MATCH(score=s)
    live = liveness.score(samples)                      # exception, NaN or outside 0..1 → ERROR (password)
    if live >= liveness.threshold: return MATCH(score=s)   # unless cancelled or past the deadline
    failures += 1 ; streak = 0 ; samples.clear()          # start over with fresh frames
    if failures >= max_failures: return NO_MATCH("spoof suspected")
return CANCELLED if cancel else TIMEOUT(score=best)
finally: camera.close()
```
No or several faces, a small face, a bad pose or a low match score clear the sample list, so every scored frame also
matched the user. The number of frames needed is the larger of `consecutive_matches` and `liveness.frames`.
Dark frames do not reset the streak. Gated frames still refresh `last_face`, so a present but turned face does not trigger the "no face" abort. Counters
`frames dark noface multi small pose scored` and the best score are returned as `detail` (integers, one float, and `live=<score>` or `live=-` when liveness is enabled, then `cam=<position>` if the camera has a `position`) on
MATCH, TIMEOUT and the "no face" NO_MATCH, with `score=best`. An optional `on_frame(dict)` hook receives plain numbers
per frame (`gate`, `yaw`, `pitch`, `face_ratio`, `score`, and a `liveness` event with the liveness score) and powers `bioauth test --frames`; errors in it are ignored. Any unexpected exception becomes ERROR with the exception name.

### Enrollment — `face/enroll.py`
`enroll(user, n=8, add=False)` is the CLI loop: it opens the camera, feeds frames to `EnrollSession` (section 13), prints
each step and hint when it changes, gives up after 120 s (`EnrollmentError`), and saves only a complete batch through
`face/samples.py`. Gates: exactly one face, not too dark, not blurry (Laplacian variance ≥ 30), large enough, inside the
pose limits loosened 1.5x. If the existing set uses another `model_id`, `add=True` starts fresh.

## 10. FileTemplateStore — `storage/file_store.py`

- Layout: `<root>/<user>/face.npz` (array `embeddings`, float32) and `<root>/<user>/face.json`
  (`model_id`, `format_version`, `created`, optional `batches`).
- Username validated against `^[a-z_][a-z0-9_.-]{0,31}$` (and not `.` or `..`), which blocks path traversal.
- Write: dir 0700, write `*.tmp` 0600 → `fsync` → `os.replace`. Root-owned.
- Load: refuse a root directory that is not a real directory, not root-owned or group/world-writable, and user dirs or files that are symlinks, not owned by root or accessible by group/others. `np.load(..., allow_pickle=False)`.
  Unknown `format_version` → `TemplateError`.

## 11. FprintdModality — `fingerprint/fprintd.py`

System bus, service `net.reactivated.Fprint`:
```
dev = Manager.GetDefaultDevice()                  # NoSuchDevice → UNAVAILABLE
Device.Claim(user)                                # AlreadyInUse → UNAVAILABLE
Device.VerifyStart("any")
wait for VerifyStatus(result, done):
   verify-match → MATCH
   verify-no-match (done) → NO_MATCH
   retry-* / swipe-too-short etc. → keep waiting
   cancel / deadline → VerifyStop → CANCELLED/TIMEOUT
finally: VerifyStop (ignore errors); Release
```
`is_available()`: jeepney is importable and a device exists. `is_enrolled(user)`: `ListEnrolledFingers(user)` is non-empty.

## 12. Entry points

### `bioauth-pam` — `cli/pam_entry.py`
```
ctx = PamContext from env (PAM_USER, PAM_SERVICE, PAM_TYPE, PAM_RHOST, PAM_TTY)
PATH = fixed safe value ; umask 077 ; alarm(15)         # backstop until the config is read
setup syslog logging
try:
    cfg = load_config(DEFAULT_PATH, require_root_owned=True)     # file and its directory must be root-owned, not writable
    signal.alarm(int(cfg.general.timeout_seconds) + 2)     # hard backstop; SIGALRM → os._exit(1)
    ok, reason = policy.check(ctx, cfg.policy) ; if not ok: log; exit 1
    req = AuthRequest(ctx.user, ctx.service, monotonic() + cfg.general.timeout_seconds)
    r = orchestrator.run(build_modalities(cfg), req, cfg.policy.mode)
    log(r) ; exit 0 if r.outcome is MATCH else 1
except BaseException: log ; exit 1
# entry(): flushes logs, then os._exit(code) so worker threads cannot delay the exit
```

### `bioauth` CLI — `cli/main.py` (argparse)
Global option: `--config FILE` (or `BIOAUTH_CONFIG`) for the CLI only. Exit codes: 0 ok, 1 failure/no match, 2 error
(`BioauthError`, printed as `error: ...`). `--user` defaults to `SUDO_USER`, else the current user.

| Command | Root | Notes |
|---|---|---|
| `enroll face [--user U] [--add]` | yes | Defaults to `SUDO_USER` |
| `enroll finger [--user U]` | yes | Runs `fprintd-enroll U` |
| `list` | yes | Enrolled modalities per user |
| `remove face [--user U]` | yes | |
| `test [--user U] [--service S] [--frames]` | yes | Full pipeline without PAM. `--service` defaults to the first service in the config. Prints the policy decision, the liveness setting (`on` with threshold/frames/tries, or `OFF`), each modality's availability and the result with score, detail counters and ms. `--frames` prints one line per frame: yaw, pitch, face_ratio, score or rejecting gate, and a `liveness check live=...` line per scored round |
| `doctor [--write-config] [--force]` | no (write needs root) | Python/OpenCV versions, tools (python, venv, curl/wget, sha256sum, loginctl, pamtester, v4l2-ctl, fprintd), the user's login sessions (Class, Type, Remote, State, LockedHint), cameras under `/dev/v4l/by-id`, the four models with checksum status, fprintd and jeepney, display-manager services and whether bioauth is enabled, config presence/permissions/parse, liveness state (a clear WARNING if disabled), template store permissions, and the window's needs (PySide6 and tomlkit found without importing Qt, `pkexec`, the polkit action pointing at this installation's script, a warning for a `polkit-1` rule). `--write-config` writes the config (root, atomic, 0644) and refuses to overwrite without `--force`; it includes `[face.liveness]`, the cameras found (or a placeholder) and the display-manager services as `lockscreen_only` |
| `gui` | no (refused as root) | Opens the window (section 13) |
| `gui-helper` | via `pkexec` only | Root side of the window (section 13); not for direct use |
| `pam enable <service>` | yes | See below |
| `pam disable <service> \| --all` | yes | `--all` disables every service that has a bioauth block |
| `pam status <service> \| --all` | no | `--all` lists enabled services |

### PAM file editing — `cli/pam_config.py`
- Only edits `/etc/pam.d/<service>`, never `common-*`.
- Inserts the block immediately before `@include common-auth` when present, otherwise before the first `auth` line
  (no `auth` line → error):
  ```
  # >>> bioauth
  auth [success=done default=ignore] pam_exec.so quiet <prefix>/venv/bin/bioauth-pam
  # <<< bioauth
  ```
- Refuses symlinks, invalid service names and a `bioauth-pam` that is not a root-owned regular file. Writes `<file>.bioauth.bak` the first time. The write is atomic (tmp + `os.replace`) and preserves mode/owner.
- Idempotent: `enable` on an already-enabled file is a no-op. `disable` removes only the marked block.
- `doctor` warns on Debian-family systems that `pam-auth-update` manages `common-*`, which we leave alone.

### Failure table

Every row ends in the password prompt (exit 1).

| Situation | Result |
|---|---|
| Policy denies (service not enabled, remote, root, not locked, unknown user) | exit 1 before any modality runs; reason in the log |
| Config missing, unreadable, invalid, or not root-owned / group- or world-writable (also its directory) | exit 1 |
| Not enrolled, or enrolled with another embedder model | face UNAVAILABLE |
| Camera missing or busy | face UNAVAILABLE |
| Template unreadable or unsafe permissions | face UNAVAILABLE |
| No usable face for `no_face_abort_seconds` | NO_MATCH ("no face") |
| No match before the deadline | TIMEOUT with counters |
| Embedding dimension mismatch, any unexpected exception | ERROR |
| Modality raises or returns a wrong type | ERROR (orchestrator) |
| Deadline plus 0.5 s grace passes | orchestrator TIMEOUT |
| Hard alarm (`timeout_seconds` + 2 s, 15 s before the config is read) | process exits 1 |
| Fingerprint: no fprintd device, jeepney missing, device busy | UNAVAILABLE |

### Liveness failure table

| Situation | Result | PAM outcome |
|---|---|---|
| Score below `threshold` | Start over with fresh frames; after `max_failures` rounds NO_MATCH ("spoof suspected") | password |
| Liveness model file missing | `ConfigError` when building the checker | password |
| Checker raises | ERROR ("liveness error") | password |
| Score is NaN or outside 0..1 | ERROR ("liveness score invalid") | password |
| Enabled but no checker built | ERROR ("liveness checker missing") | password |
| Deadline or cancel after a pass | TIMEOUT / CANCELLED, not MATCH | password |
| `enabled = false` (explicit only) | Layer skipped; `doctor` warns | match as before |

### Scripts — `scripts/`
- `install.sh [--with-fingerprint] [--no-gui]` (root): checks for python3 ≥ 3.11 with venv, `sha256sum`, `loginctl`, `curl` or `wget`
  (not needed if the checkout's models already verify) and, with the flag, fprintd; lists everything missing and
  changes nothing. `PREFIX` must be an absolute path of letters, digits and `/ . _ + -`, because it goes into the PAM
  line, a `.desktop` `Exec` line and XML. Then builds a fresh venv in `$PREFIX/venv` (default `/opt/bioauth`) from a
  private copy of the sources, keeping the old venv until the new one works (restored on failure). It copies the
  verified models (or runs `fetch_models.sh`), makes the tree root-owned, world-readable and not group/world-writable
  (the window runs as the user; umask is set to 022 for the same reason), creates `/etc/bioauth` and
  `/var/lib/bioauth` (0700) if missing without touching their contents, and links `bioauth` into `/usr/local/sbin`.
- The window is installed by default, after the venv build succeeded: the `[gui]` extra (about 250 MB), the polkit
  action (`$POLKITDIR`, default `/usr/share/polkit-1/actions`) and the menu entry (`$APPDIR`, default
  `/usr/local/share/applications`), both filled from `data/`, mode 0644, written to a temporary file and moved.
  A missing `pkexec`, or a PySide6 that cannot be imported (offscreen check), is a warning, not a failure.
  `/usr/local/sbin` is often not on a normal user's `PATH` and `bioauth gui` is run as that user, so the script is
  also linked into `$USERBINDIR` (default `/usr/local/bin`); an existing file there that is not this prefix's link is
  left alone. With `--no-gui` the action, entry and link of an earlier install of this prefix are removed.
  Re-running is the upgrade path: the venv is tied to the Python version, config and templates are kept.
- `fetch_models.sh [DEST]`: downloads the four models, verifies each against `models/models.sha256`, and installs
  them only if all match.
- `uninstall.sh [--purge]` (root): runs `bioauth pam disable --all` first and stops if it fails, removes the prefix
  and the links, and removes the polkit action, menu entry and `$USERBINDIR` link if they point into the prefix;
  `--purge` also deletes `/etc/bioauth` and `/var/lib/bioauth`.

## 13. Desktop window and root helper

See HLD section 9 for the split. `core`, `face`, `storage`, `admin` and `cli` never import `bioauth.gui` or PySide6 at
module level; `bioauth gui` imports it lazily and prints how to install it if it is missing (exit 2).

### EnrollSession — `face/enroll.py`
Pure state machine: no camera, no sleeping, no printing. The CLI loop and the window both drive it.
```
EnrollSession(detector, embedder, *, limits: EnrollLimits, existing=(), n=8)
  .process(frame, now) -> EnrollUpdate
  .vectors  .model_id  .done
EnrollUpdate(faces, step, total, title, hint, hold, state, captured, done)
  state: "waiting" | "holding" | "captured" | "multiple" | "done" ; hold: 0..1 ; faces: list[FaceBox]
```
- Steps: straight, slight left, slight right, chin up, chin down, closer, back, smile. Step 1 records the neutral
  yaw, pitch and face ratio. Later targets are offsets from it. Signs follow the raw (unmirrored) image: turning to
  the user's own left raises `yaw`; chin up lowers `pitch`.
- All samples must stay inside the loosened unlock pose limits (`POSE_LOOSEN`) and above `min_face_ratio`.
- A pose must be held for `HOLD_SECONDS` = 1.0; gaps up to 0.25 s do not reset it, and neither do slow
  frames (less than 1 s apart) with nothing off target in between. The sample is the frame that completes the hold.
- It cannot get stuck: after `RELAX_AFTER` = 12 s on one step, any pose inside the limits counts, and the near-duplicate
  limit goes from 0.95 to 0.985 and only looks at the new samples. The caller owns the overall timeout.
- Every sample after the first needs cosine ≥ `SAME_PERSON_MIN` = 0.363 (SFace's published threshold) to the first. When
  adding, the first sample must also reach it against an existing one.
- Several faces: state `multiple`, the hold resets.

### Samples — `face/samples.py`
`BATCH = 8`, `MAX_SAMPLES = 24`.
- `check_batch(vectors, model_id, expected_model_id, existing=None, *, size=BATCH)` → list of float32 arrays, or `EnrollmentError`:
  matching model, exactly `size` vectors (the helper keeps the default), equal non-zero dimension (at most 4096), finite, unit length ± 1e-3, no
  pair above 0.995, all ≥ `SAME_PERSON_MIN` to the first, and with `existing` the same dimension and same person.
- `merge(existing, batch, *, user, model_id, now)` → `FaceTemplateSet`. Appends a batch; while the total is above
  `MAX_SAMPLES`, drops the oldest added batch. `batches[0]` is the base and is never dropped; if the base alone leaves
  no room, it raises and asks for a re-enrollment.
- `FaceTemplateSet.batches: list[int]` is stored in `face.json` as an optional key, so `format_version` stays 1 and older
  code still reads the file. Missing or inconsistent → everything counts as the base.

### Config fields and edits — `admin/fields.py`, `admin/config_edit.py`
`FIELDS`: tuple of `Field(key, tab, label, help, kind, editable, minimum, maximum, step, choices, unit, reason)`, with
dotted keys such as `face.match_threshold`. Tabs: General, Policy, Face, Liveness, Cameras. The window renders it; the
helper enforces it. `reason` says why a locked field is read-only. `current_values(cfg)` gives every field's value,
`check_value(field, value)` returns "" or the error; both window and helper use them.

| Editable | Limits set by the window and helper (on top of `parse_config`) |
|---|---|
| `general.timeout_seconds`, `general.no_face_abort_seconds`, `general.log_level` | 1–30 s, 0.5–30 s |
| `face.match_threshold`, `face.consecutive_matches` | 0.40–0.95, 2–20 |
| `face.min_brightness`, `max_yaw`, `pitch_min`, `pitch_max`, `min_face_ratio` | 0–255, 0.05–0.40, 0.20–0.80 (both pitch keys), 0.10–0.60 |
| `face.liveness.threshold`, `frames`, `max_failures` | 0.50–0.99, 3–20, 1–5 |
| `face.camera.devices` (only for type `opencv`) | non-empty, no duplicates; each entry already in the file or present in `/dev/v4l/by-id` |

Everything else is read-only. `apply_changes(path, changes, base_sha256, …)`: refuse unknown, locked or out-of-range
keys and wrong types → file and directory must be root-owned → the hash must match the file the window loaded (else
"changed on disk, reload") → edit with tomlkit → `parse_config` on the result → write `config.toml.bak` → atomic replace,
0644. Any failure leaves the file untouched.
- The config is opened without following symlinks, must be a regular file of at most 256 KiB, and is hashed (SHA-256) and
  edited from the same bytes. A lock on the directory allows one writer at a time.
- The parsed result must equal the old data with only the requested keys changed. A missing section is created; a new
  `[face.camera]` also gets `type = "opencv"`, without which it would be invalid.
- "Present in `/dev/v4l/by-id`" means the full path of any entry there.

### Protocol — `admin/protocol.py`
One JSON object per line, UTF-8. Requests are limited to 64 KiB, answers to 256 KiB. An oversized or malformed request
gets an error answer (`id` null) and the helper exits.
```
→ {"id": 1, "cmd": "status"}
← {"id": 1, "ok": true, "data": {...}}   |   {"id": 1, "ok": false, "error": "message for the user"}
← {"id": 7, "event": "frame", "data": {...}}      # only while test_unlock runs
```
Arguments are top-level keys next to `id` and `cmd`. `id` is a positive integer. NaN, infinities, duplicate keys and
non-objects are malformed.
On start the helper sends `{"id": 0, "event": "ready", "data": {"protocol": 1}}`, or an `ok: false` line and exits.

| `cmd` | Arguments | Notes |
|---|---|---|
| `status` | – | `enrolled`, `samples`, `batches`, `created`, `model_ok`, `services` {name: {rule, enabled}} (display managers present and services in the config), `config_error`, `store_error` ("" if fine) |
| `save_samples` | `model_id`, `vectors`, `mode` = `replace` / `add` | `check_batch`, then `merge` or a new set; answers `samples`, `batches` |
| `remove_samples` | – | |
| `save_config` | `changes`, `base_sha256` | answers with the new hash |
| `test_unlock` | – | real `FaceModality` with the configured timeout; frame events, then `outcome`, `score`, `detail`, `ms`, `matched` |
| `cancel` | – | cancels a running test; always accepted |
| `set_service` | `service`, `enabled` | display-manager services only; enabling needs rule `lockscreen_only`, face unlock on and a usable enrollment; disabling needs nothing else. Answers `enabled`, `changed` |

Unknown commands, and missing, extra or wrongly typed arguments, are errors.

### Helper — `admin/helper.py`
- Needs euid 0 and `PKEXEC_UID`; the uid must exist and not be 0. No other user, path or environment input is accepted:
  config is `DEFAULT_PATH`, root-owned. Sets a fixed `PATH`, umask 077 and drops `BIOAUTH_CONFIG`.
- Refuses to start with any `polkit-1` rule in the config. `lockscreen_only` is refused too, because a program in the
  user's session can set `LockedHint` itself. The config is re-read for each command. If it is missing or invalid the
  helper still runs, but only `status`, `cancel` and disabling a service work (PAM cannot unlock with an invalid config
  either).
- The main thread reads stdin with a 5 minute idle limit; a running test counts as activity. `test_unlock` runs in a
  worker thread; other commands meanwhile answer "busy". End of input cancels the test and exits.
- A test that has not stopped 3 s after being cancelled, or 10 s past its timeout, is answered "the camera did not
  respond" and the process is killed with `os._exit`, which frees the camera. A window that stops reading for 10 s also
  ends the session; preview frames are dropped while the pipe is full.
- The protocol uses a private copy of stdout; fd 1 points at stderr, so stray prints cannot corrupt it. The window must
  drain stderr.
- Frame events: the frame as a JPEG at most 320 px wide (base64), at most 10 per second plus any with a
  liveness score, face boxes in the scaled coordinates, score and gate. They use a separate `FaceModality.on_view` hook; `on_frame` stays numbers only.
  Data: `{"jpeg", "w", "h", "boxes": [[x, y, w, h, score]], "gate", "score", "liveness"}`.
- Each change is logged to syslog (`gui-helper user=… action=… result=…`), never vectors, frames or config values.
- polkit action `org.bioauth.gui-helper`: `allow_any` and `allow_inactive` = `no`, `allow_active` = `auth_admin`, bound to
  the venv's `bioauth` path and first argument `gui-helper`.

### Window — `gui/`
`app.py` (process start), `window.py` (assembly, layout, config and service actions), `flow.py` (camera ownership,
enroll, save and test steps), `config_panel.py`, `enroll_panel.py`, `system_panel.py`, `helper_client.py`,
`worker.py`, plus `theme.py`, `primitives.py` and `camera_view.py`.
- Two columns: config tabs on the left; camera, actions, progress, system card and messages on the right. Below
  900 px (more with large fonts) one scrolling column, camera first. System light/dark, sizes from tokens in
  device-independent pixels. Window size is not remembered.
- `bioauth gui` refuses root and `--config`, and a session without a display (exit 2). Desktop file name
  `org.bioauth.gui`. Ctrl+C closes the window.
- `CameraView.set_view(image, boxes, info)`: mirrored preview, corner-bracket box, label
  `Face 0.94 · Liveness 0.72 (needs 0.95) · hint` (`Match` instead of `Face` during a test unlock); border
  filling with `hold`, flash on capture. Green for one usable face, amber for several or a score under its threshold. Box position is smoothed.

**Helper client.** `HelperClient.request(cmd, on_done, **args)`; `on_done(data, "")` or `on_done(None, message)`.
- `/usr/bin/pkexec /opt/bioauth/venv/bin/bioauth gui-helper`, both absolute, started on the first request with `/` as
  working directory; requests wait for `ready`. Exit 126 or 127 before `ready` becomes a plain message.
- Answers over 256 KiB or not understood end the helper. A helper that ends fails every waiting request once; the next
  request starts a new one. Closing shuts its stdin and waits 1 s; a slower one is reaped after the window is gone.
- One `QProcess` is restarted for each helper (deleting one with Python slots from its own signals crashes PySide).

**Camera worker.** A `QThread` owning camera and models: `set_config`, `start_camera`, `stop_camera() -> ticket`
(answered by `camera_released(ticket)`), `enroll`, `trial(vectors, model_id)`, `cancel_task`. Releasing the camera keeps
the task. A new view is sent only after the last was shown, so frames are dropped, not queued. Task time (the 120 s
enrollment limit, the 8 s trial) counts only with the camera on.
- Preview: frames passing the unlock gates are kept, `liveness.frames` in a row, and scored every 0.5 s. This is for
  display only. A checker that is missing or fails shows a hint and the preview goes on. The match score is not shown
  live, because the saved template is readable by root only.
- Trial: the unlock gates and `match_threshold` on consecutive frames, against the new vectors, then liveness. No match
  in time blocks saving (*Try again* or *Discard*). Liveness below the threshold `max_failures` times, or failing to
  run, warns and still allows saving. Nothing is saved until the user presses *Save*.
- A missing model file is named. A camera that will not open, or gives no frame for 3 s, is released with *Retry*.

**Flow.**
- The camera is released when the application is not active, when hidden, minimised or closed, and before
  `test_unlock`. Capturing is paused then and cancelled after 10 s away. Captured vectors survive losing focus (the
  password prompt takes it) and a failed save.
- *Enroll* and *Add samples* save with `add`, which is safe when the window does not know yet what is enrolled.
  *Re-enroll* uses `replace` and, like *Remove*, asks first. The enrollment is shown after the first helper call.
- Test unlock: `status` first, so the password prompt is over before the test starts; then release the camera, wait
  for the acknowledgement (5 s at most), `test_unlock`. Losing focus sends `cancel`; the camera is reopened only after
  the helper has answered. The result shows the match and liveness scores with pass marks, then one plain sentence, made
  from `outcome`, `score` and `detail`.
- Settings can't be saved or reloaded during capture, a test, saving or removing.

**Settings.** The file is read once as the user with the root-ownership checks. Only changed keys are sent, with the
hash of those bytes. A file value outside the window's limits is shown unclamped and not sent unless changed. *Reload
file* drops unsaved edits. A missing or invalid config hides the editor and says how to create it; the switches and
doctor keep working.

**System card.** A switch for each display-manager PAM file present; its state is read from the file, and it moves only
after the helper confirms. Turning on shows the recovery steps from `docs/RECOVERY.md` and asks for confirmation; it
needs the `lockscreen_only` rule and, if known, an enrollment. Turning off asks nothing.

### Window and helper failure table

| Situation | Result |
|---|---|
| polkit prompt dismissed or wrong password | Message; nothing changed; the next action asks again |
| Helper exits (idle, crash) | Current action fails with a message; the next action starts a new helper |
| Config edited outside the window | Save refused; Reload offered |
| Camera busy or missing | Message in the camera view with Retry; config and switch keep working |
| Model file missing | Message naming the file; config and switch keep working |
| No display, or PySide6 not installed | `error: …`, exit 2 |

## 14. Logging

stdlib `logging` → `SysLogHandler("/dev/log")`, ident `bioauth`. One line per attempt:
`service=… user=… decision=… modality=… outcome=… score=0.52 detail="frames=38 dark=0 noface=2 multi=0 small=4 pose=21 scored=11 best=0.43 live=0.98 cam=1" ms=840` (`detail` is quoted with its spaces kept; double quotes, backslashes and control characters in it are replaced; at most 160 chars; `live=` appears only when liveness is enabled). Never embeddings, images or env dumps.

## 15. Testing strategy

| Level | What | Needs |
|---|---|---|
| Unit (CI) | orchestrator (first-wins, all, cancel, timeout), matcher, policy matrix, config validation, `module:Class` resolution, store permissions/atomicity/username validation, PAM file editing on temp copies | Nothing (fakes) |
| Liveness (CI) | modality flow with a fake `LivenessChecker` (pass, low score, retries, errors, NaN, disabled), config defaults and validation, MiniFASNet preprocessing with fake nets | Nothing (fakes) |
| Installer (CI) | `sh -n` on scripts, model list pinned and fetched, fetch refuses a bad hash (fake curl), installer wants a download tool unless all pinned models verify, doctor reports model files and liveness state | Nothing |
| Enrollment and samples (CI) | every step, hold, relax, second face, second person; batches, cap, old templates | Nothing (fakes) |
| Helper (CI) | malformed, oversized, unknown and forbidden requests, root and missing `PKEXEC_UID`, `polkit-1`, idle exit, busy, failed config writes | Nothing (fakes, temp files) |
| Window (CI) | Qt `offscreen` platform with a fake worker and helper client; skipped without PySide6 | PySide6 |
| Model (opt-in, `-m models`) | YuNet on a blank frame, SFace embedding, MiniFASNet loads and scores in 0..1, a missing model is a `ConfigError` | Downloaded models |
| Manual | `bioauth test`, `pamtester` on a throwaway service, fallback with the camera unplugged/busy/not enrolled | Hardware, root |
