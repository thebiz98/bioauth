# bioauth — Low-Level Design

Read `docs/HLD.md` first. This document describes modules, types, interfaces and algorithms.

## 1. Repository layout

```
bioauth/
├── .gitignore  .githooks/pre-commit  AGENTS.md  CLAUDE.md
├── README.md  CONTRIBUTING.md  SECURITY.md  LICENSE
├── pyproject.toml            # requires-python >= 3.11
│                             # deps: numpy, opencv-python-headless
│                             # extras: [fingerprint] = jeepney ; [dev] = pytest, ruff
├── config/config.example.toml
├── docs/HLD.md  docs/LLD.md  docs/RECOVERY.md
├── scripts/install.sh  uninstall.sh  fetch_models.sh
├── models/models.sha256      # weights (*.onnx) are gitignored and fetched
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
│   │   ├── enroll.py         # enrollment flow
│   │   ├── matcher.py        # cosine scoring
│   │   ├── quality.py        # brightness / blur checks
│   │   ├── camera_opencv.py  # OpenCVCamera
│   │   ├── camera_replay.py  # ReplaySource (images/video → frames; tests & demos)
│   │   ├── detector_yunet.py # YuNetDetector (cv2.FaceDetectorYN)
│   │   └── embedder_sface.py # SFaceEmbedder (cv2.FaceRecognizerSF)
│   ├── fingerprint/
│   │   └── fprintd.py        # FprintdModality (D-Bus via jeepney, imported lazily)
│   ├── storage/
│   │   └── file_store.py     # FileTemplateStore
│   └── cli/
│       ├── main.py           # `bioauth` command
│       ├── pam_entry.py      # `bioauth-pam` command
│       ├── doctor.py         # hardware/system detection
│       └── pam_config.py     # safe editing of /etc/pam.d files
├── tests/
│   ├── fakes.py              # FakeCamera, FakeDetector, FakeEmbedder, FakeModality, MemoryStore
│   ├── test_orchestrator.py  test_matcher.py  test_policy.py  test_config.py
│   ├── test_face_modality.py test_store.py    test_pam_config.py
│   └── data/                 # synthetic / public-domain images only; data/private/ is gitignored
├── .github/workflows/ci.yml  # ruff + pytest (fakes only); model tests opt-in via marker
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
- Validation: unknown top-level keys → `ConfigError`. Thresholds and timeouts are range-checked.
  Policy rule values ∈ {`allow`, `lockscreen_only`}.
- `[face]` gate keys: `match_threshold` (default 0.50, in (0, 1)), `max_yaw` (0.15, in (0, 1]), `pitch_min` (0.35) and
  `pitch_max` (0.75), each in (0, 1) with `pitch_min < pitch_max`, and `min_face_ratio` (0.25, in (0, 1)).
- Example: see `config/config.example.toml`.

## 6. Registry — `core/registry.py`

```python
BUILTINS = {
  "camera":   {"opencv": "bioauth.face.camera_opencv:OpenCVCamera",
               "replay": "bioauth.face.camera_replay:ReplaySource"},
  "detector": {"yunet":  "bioauth.face.detector_yunet:YuNetDetector"},
  "embedder": {"sface":  "bioauth.face.embedder_sface:SFaceEmbedder"},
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
1. `pam_type == "auth"`.
2. The user exists (`pwd.getpwnam`). Root is refused unless `allow_root`.
3. `ctx.service in cfg.services`.
4. `skip_remote` and `rhost` non-empty → deny.
5. Rule `lockscreen_only`: `loginctl list-sessions --output=json` is used to find the user's sessions (matched by uid and
   name). For each, one `loginctl show-session <id> -p Class -p Type -p Remote -p State -p LockedHint` call must
   show `Class=user`, `State` not `closing`, `Type` in {`x11`, `wayland`, `mir`}, `Remote=no` and, when
   `policy.require_locked` is true (default), `LockedHint=yes`. A session whose `show-session` fails is skipped.
   Reasons: `no graphical session`, `session not locked`, `loginctl unavailable` (loginctl failed or bad JSON).
   Anything but a qualifying session → deny. There is no `/run/systemd/users/<uid>` fallback: it cannot tell a graphical
   session from a TTY one. A TTY or SSH login therefore no longer lets the GDM login screen accept a face.
6. Allow.

## 9. Face pipeline

### OpenCVCamera — `face/camera_opencv.py`
`__init__(devices: list[str], width=640, height=480, warmup_frames=5, open_timeout=1.5, fourcc="MJPG")`.
`open()` tries each device in order with `cv2.VideoCapture(path, cv2.CAP_V4L2)`. The first one that delivers a frame
within `open_timeout` wins. If none does → `DeviceUnavailable`. Grayscale/IR frames are converted to BGR. `close()` releases the device.

### YuNetDetector / SFaceEmbedder
- YuNet: `cv2.FaceDetectorYN.create(model, "", (w, h), score_threshold=min_score)`. Calls `setInputSize` per frame size.
- SFace: `cv2.FaceRecognizerSF.create(model, "")`. `alignCrop(frame, face_row)` → `feature()` → L2-normalise.
  `model_id = "sface-2021dec"`.

### Matcher — `face/matcher.py`
`best_score(e: Embedding, tpl: FaceTemplateSet) -> float` = max cosine similarity over enrolled vectors.
Config default threshold 0.50 (SFace reference 0.363; stricter, since frontal matches score 0.65+ and a head turned well away still reached 0.42).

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
tpl = store.load(user)
if tpl is None or tpl.model_id != embedder.model_id → UNAVAILABLE("not enrolled / re-enroll")
open camera (DeviceUnavailable → UNAVAILABLE)
discard warmup_frames
streak = 0 ; last_face = now
loop while not cancel and now < deadline:
    f = read() ; if None or too_dark(f): continue
    faces = detect(f)
    if len(faces) != 1:
        streak = 0
        if now - last_face > no_face_abort_seconds: return NO_MATCH("no face")
        continue
    last_face = now
    if face_ratio < min_face_ratio:        streak = 0 ; small += 1 ; continue    # size gate
    if not is_frontal(pose(faces[0])):     streak = 0 ; pose += 1  ; continue    # pose gate
    s = best_score(embed(f, faces[0]), tpl)
    best = max(best, s)
    streak = streak + 1 if s >= threshold else 0
    if streak >= consecutive_matches: return MATCH(score=s)
return CANCELLED if cancel else TIMEOUT(score=best)
finally: camera.close()
```
Gated frames still refresh `last_face`, so a present but turned face does not trigger the "no face" abort. Counters
`frames dark noface multi small pose scored` and the best score are returned as `detail` (integers and one float) on
MATCH, TIMEOUT and the "no face" NO_MATCH, with `score=best`. An optional `on_frame(dict)` hook receives plain numbers
per frame (`gate`, `yaw`, `pitch`, `face_ratio`, `score`) and powers `bioauth test --frames`; errors in it are ignored.

### Enrollment — `face/enroll.py`
`enroll(user, n=8, add=False)`: capture loop with gates (exactly one face, not too dark, not blurry). Waits ≥ 0.3 s
between samples to get pose variety. Applies the size gate and the pose gate with the pose limits loosened 1.5x. Rejects near-duplicates (cosine > 0.95 to an accepted sample). Prompts on the terminal
(slight movements only, such as "raise your chin a little"). Saves a `FaceTemplateSet`. `add=True` appends to the existing set if the `model_id` matches.

## 10. FileTemplateStore — `storage/file_store.py`

- Layout: `<root>/<user>/face.npz` (array `embeddings`, float32) and `<root>/<user>/face.json`
  (`model_id`, `format_version`, `created`).
- Username validated against `^[a-z_][a-z0-9_-]{0,31}\$?$`, which blocks path traversal.
- Write: dir 0700, write `*.tmp` 0600 → `fsync` → `os.replace`. Root-owned.
- Load: refuse files not owned by root or writable by group/others. `np.load(..., allow_pickle=False)`.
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
setup syslog logging
signal.alarm(int(cfg.general.timeout_seconds) + 2)     # hard backstop
try:
    cfg = load_config(DEFAULT_PATH, require_root_owned=True)
    ok, reason = policy.check(ctx, cfg.policy) ; if not ok: log; exit 1
    req = AuthRequest(ctx.user, ctx.service, monotonic() + cfg.general.timeout_seconds)
    r = orchestrator.run(build_modalities(cfg), req, cfg.policy.mode)
    log(r) ; exit 0 if r.outcome is MATCH else 1
except BaseException: log ; exit 1
```

### `bioauth` CLI — `cli/main.py` (argparse)
| Command | Root | Notes |
|---|---|---|
| `enroll face [--user U] [--add]` | yes | Defaults to `SUDO_USER` |
| `enroll finger [--user U]` | yes | Runs `fprintd-enroll U` |
| `list` | yes | Enrolled modalities per user |
| `remove face [--user U]` | yes | |
| `test [--user U] [--service S] [--frames]` | yes | Full pipeline without PAM. Prints policy decision, scores, detail counters, timings. `--frames` prints one line per frame: yaw, pitch, face_ratio, score or rejecting gate |
| `doctor [--write-config]` | no (write needs root) | Cameras, fprintd devices, PAM services, DM/DE, permissions, models |
| `pam enable/disable/status <service> \| --all` | yes | See below |

### PAM file editing — `cli/pam_config.py`
- Only edits `/etc/pam.d/<service>`, never `common-*`.
- Inserts, before the first `auth` line:
  ```
  # >>> bioauth
  auth [success=done default=ignore] pam_exec.so quiet <prefix>/venv/bin/bioauth-pam
  # <<< bioauth
  ```
- Writes `<file>.bioauth.bak` the first time. The write is atomic (tmp + `os.replace`) and preserves mode/owner.
- Idempotent: `enable` on an already-enabled file is a no-op. `disable` removes only the marked block.
- `doctor` warns on Debian-family systems that `pam-auth-update` manages `common-*`, which we leave alone.

## 13. Logging

stdlib `logging` → `SysLogHandler("/dev/log")`, ident `bioauth`. One line per attempt:
`service=… user=… decision=… modality=… outcome=… score=0.52 detail=frames=38_dark=0_noface=2_multi=0_small=4_pose=21_scored=11_best=0.43 ms=840` (`detail` cleaned, at most 160 chars). Never embeddings, images or env dumps.

## 14. Testing strategy

| Level | What | Needs |
|---|---|---|
| Unit (CI) | orchestrator (first-wins, all, cancel, timeout), matcher, policy matrix, config validation, `module:Class` resolution, store permissions/atomicity/username validation, PAM file editing on temp copies | Nothing (fakes) |
| Model (opt-in, `-m models`) | YuNet+SFace on `tests/data` via ReplaySource | Downloaded models |
| Manual | `bioauth test`, `pamtester` on a throwaway service, fallback with the camera unplugged/busy/not enrolled | Hardware, root |
