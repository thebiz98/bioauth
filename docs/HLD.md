# bioauth — High-Level Design

## 1. Goal

Unlock a Linux desktop with a webcam (face) and/or a fingerprint reader, through the standard PAM stack.
The project is a reusable scaffold: clone it, describe your hardware in one config file, enroll and enable.
The core never depends on specific hardware.

### Non-goals
- Writing fingerprint sensor drivers. We rely on fprintd/libfprint.
- Strong anti-spoofing on RGB cameras. The built-in liveness check blocks ordinary photos and makes phone or tablet
  video harder, but it does not stop masks or targeted attacks. Face unlock stays a **convenience** feature.
- Replacing the password. The password always remains a working fallback.

## 2. Key decisions

| Topic | Decision | Why |
|---|---|---|
| Language | Python ≥ 3.11 | Mature OpenCV bindings, `tomllib` in the stdlib, easy for contributors to extend |
| PAM integration | `pam_exec.so` runs `bioauth-pam` per attempt | No C module, no daemon, nothing listening; same code path runnable from a terminal |
| Daemon | Not in v1 | Camera warm-up dominates latency and the camera can't stay open (privacy/LED). The core is entry-point-agnostic, so a daemon can be added later |
| Face models | OpenCV YuNet (detector, MIT) + SFace (embedder, Apache-2.0), ONNX | No dlib build, permissive licenses, ~100 ms load |
| Liveness | MiniFASNet V1SE + V2 (Apache-2.0), ONNX, on by default | Blocks ordinary photos with small models and no extra dependency; sits behind a `LivenessChecker` interface so IR or other checkers can replace it |
| Fingerprint | fprintd over D-Bus | fprintd already abstracts sensor hardware; no extra driver layer |
| Desktop window | Qt 6 (PySide6-Essentials), optional `[gui]` extra, installed by default | One toolkit for every desktop, follows light/dark and HiDPI; the unlock path never imports it |
| Root actions from the window | `pkexec bioauth gui-helper`, a small helper with a fixed command list | A GUI must not run as root; the helper is small enough to review and test |
| Default scope | Lock screen only | Biometric login doesn't unlock GNOME Keyring/KWallet, and RGB face is spoofable. sudo/polkit are opt-in |

## 3. Components

```
 PAM stack (/etc/pam.d/<service>)
   auth [success=done default=ignore] pam_exec.so quiet <prefix>/venv/bin/bioauth-pam
   ... normal password modules (unchanged fallback)
            │ exec as root; env PAM_USER, PAM_SERVICE, PAM_TYPE, PAM_RHOST, PAM_TTY
            ▼
 Entry points:  bioauth-pam  |  bioauth (CLI)          thin: parse → core → exit code
            ▼
 Core (no hardware, no PAM knowledge)
   Config → Registry → build_modalities()
   PolicyGate   (service rule, remote session, session state, root user)
   Orchestrator (parallel modalities, first-wins / all, deadline, cancel)
            ▼
 Modalities (Modality interface)
   FaceModality ── FrameSource   ◄ OpenCVCamera | ReplaySource | <yours>
                ── FaceDetector  ◄ YuNetDetector | <yours>
                ── FaceEmbedder  ◄ SFaceEmbedder | <yours>
                ── LivenessChecker ◄ MiniFASNetLiveness | <yours>
                ── TemplateStore ◄ FileTemplateStore | <yours>
   FprintdModality ── D-Bus → fprintd → libfprint → sensor
   <your Modality> (e.g. vendor SDK) via "module:Class"
```

**Where the interfaces are:** interfaces exist only where implementations really differ between users: camera,
detector, embedder, liveness checker, template storage and modality. Everything else is concrete code.

## 4. Authentication flow

1. An application (lock screen, sudo, …) runs its PAM stack. `pam_exec` launches `bioauth-pam` as root.
2. **PolicyGate** decides whether to try at all. Any "no" → exit 1 immediately → password prompt.
   - The service has a rule in config (absent = disabled). Rule `allow` needs nothing more; rule `lockscreen_only`
     adds the session check below.
   - Not a remote session (`PAM_RHOST` empty) when `skip_remote = true`.
   - The user is not root, unless `allow_root = true`.
   - Rule `lockscreen_only`: the user has a **local graphical logind session that is locked**
     (Type x11/wayland/mir, Remote=no, Class=user, LockedHint=yes). This tells unlock apart from first login on
     display managers that use one PAM service for both (e.g. GDM's `gdm-password`). A TTY or SSH session does not count,
     so logging in on a TTY cannot make the login screen accept a face. `require_locked = false` drops the
     LockedHint check (weaker) for desktops that do not set it; `bioauth doctor` shows your sessions' values.
3. **Orchestrator** runs the available modalities in parallel under one deadline (default 4 s).
   `mode = "any"`: the first match wins and the others are cancelled. `mode = "all"`: every modality must match (2FA).
   Inside the face modality, three layers run in order: the **detector** finds exactly one usable face, the
   **embedder** matches it to the enrolled templates, and the **liveness checker** scores the same run of matching
   frames. Before matching, each frame passes cheap gates: not too dark, one face only, face large enough, head
   roughly frontal. A dark frame is skipped; failing any other gate restarts the run of matching frames. Both the match
   and the liveness score must pass. A low liveness score starts over with fresh frames, and after `max_failures`
   rounds the attempt ends as no match. This holds for any adapters configured, but a custom model's quality is its
   author's responsibility.
4. Exit 0 → `success=done` → authenticated. Every other outcome (no match, timeout, missing camera, crash) exits
   non-zero → `default=ignore` → the normal password prompt. **bioauth can never block password authentication.**

## 5. Enrollment

- `sudo bioauth enroll face [--user <user>] [--add]` and the desktop window share one guided session. It walks through
  eight steps (straight, slight left, slight right, chin up, chin down, closer, back, smile), waits until you hold each
  pose for about a second, and measures poses relative to your own neutral pose. Every sample is quality-checked (one
  face, not too dark, not blurry, large enough, not a near-duplicate) and must resemble the first one, so a second
  person cannot be enrolled by accident.
- It stores **face embeddings only (no images)**, tagged with the embedder's `model_id`. Changing the model forces
  re-enrollment.
- Samples are kept in batches: the first enrollment is the base, `--add` appends a batch. At most 24 samples are kept;
  when a new batch does not fit, the oldest *added* batch is dropped, never the base.
- `bioauth enroll finger` hands off to `fprintd-enroll`. fprintd owns fingerprint templates.

## 6. Onboarding (using the scaffold on your machine)

1. `sudo ./scripts/install.sh`: creates a root-owned venv under `/opt/bioauth` and fetches the models (pinned SHA-256).
2. `sudo bioauth doctor --write-config`: detects cameras (`/dev/v4l/by-id`), fprintd devices, PAM services and the
   desktop/display manager, then writes `/etc/bioauth/config.toml`.
3. `sudo bioauth enroll face`, then `sudo bioauth test`.
4. Dry run with `pamtester` against a throwaway PAM service.
5. `sudo bioauth pam enable <service>` (e.g. `gdm-password`) adds the block before `@include common-auth` (or the first
   `auth` line) and keeps a `.bioauth.bak` copy. Reversible with `pam disable`.
6. After a distribution or Python upgrade, re-run `scripts/install.sh`: it rebuilds the venv and keeps config and
   enrolled templates.
7. Unusual hardware: implement the relevant interface and reference it as `type = "yourpkg.module:YourClass"`.

## 7. Security model

- **Root-owned code only.** The venv, code and models live in `/opt/bioauth` (root, 0755). Never install into a user venv or
  `~/.local`: root importing user-writable code is a privilege escalation.
- Config: `/etc/bioauth/config.toml` (root, 0644). Templates: `/var/lib/bioauth/<user>/` (dir 0700, files 0600),
  loaded without pickle. Files not owned by root, or writable by group/others, are refused.
- **Fail open to password only.** All exceptions become "not authenticated". A hard `alarm()` backstop bounds runtime.
- Remote sessions are skipped. Root is refused by default. Services are allow-listed.
- Logs go to syslog/journal: decision, modality, score, duration. Never embeddings or images.
- RGB face unlock is spoofable, and the README says so prominently. Mitigations: lock-screen-only default,
  consecutive-frame matching, a liveness check on by default (it blocks ordinary photos, makes phone or tablet video
  harder, and does not stop masks or targeted attacks), and IR cameras through the same `FrameSource` interface.
  A missing liveness model, an error or an invalid score in the checker means the password, never a skipped check;
  only an explicit `[face.liveness] enabled = false` turns it off (`bioauth doctor` warns about that).

## 8. Known limitations

- If face recognition fails, the password prompt appears only after bioauth gives up. Keep `timeout_seconds` short.
  `no_face_abort_seconds` stops early when no face is in view.
- If another application is using the camera, bioauth reports *unavailable* quickly and falls back to the password.
- SELinux/AppArmor policies may block camera access from `pam_exec` on some distributions.
- `lockscreen_only` requires systemd-logind, and a desktop that sets `LockedHint` on lock (else set `policy.require_locked = false`).
- If the display manager runs its own fingerprint conversation (`pam_fprintd`), the device may be busy. Disable
  `pam_fprintd` for services where bioauth handles fingerprint.
- The built-in liveness models expect colour frames. Infrared cameras may need their own `LivenessChecker`, or
  `enabled = false`. Liveness adds a few frames of latency and can reject real faces in poor light; tune
  `face.liveness.threshold` with `bioauth test --frames`.
- Biometric authentication doesn't unlock GNOME Keyring/KWallet, which need the password.
- The pose gate estimates **head pose**, not where the eyes are looking. With YuNet's 5 landmarks, turning the head
  away is rejected, but looking sideways with the head straight is not.

## 9. Desktop window (`bioauth gui`)

```
 bioauth gui  (your user, Qt)                    bioauth gui-helper  (root, no Qt)
   config editor, camera view, enrollment  ──►     fixed command list, JSON lines on stdin/stdout
   doctor, messages                        ◄──     answers, and preview frames during Test unlock
        opens without a password                   started by pkexec on the first protected action
```

- The window runs as the user. Reading the config, using the camera and running doctor need no root.
- **Protected actions** (save config, save or remove samples, enrollment status, Test unlock, enable/disable) go to the
  helper. polkit asks for an administrator password once per helper process. The helper takes the user only from
  `PKEXEC_UID`, refuses root, checks every request itself and exits when the window closes or after 5 idle minutes.
- The helper refuses to start if the config has any `polkit-1` rule: a face could then approve changes to face unlock.
- **Editable settings** are tuning values with safe lower limits. Settings that decide *who and what* can unlock (model
  files, component types, store root, liveness on/off, policy rules) are shown read-only; change them in the file.
- **Camera view:** a green box follows the detected face, with the detector's confidence and a hint. With several faces
  every box turns amber and capture pauses. Frames are never saved or logged.
- The window releases the camera whenever it loses focus or is hidden. Otherwise it would block face unlock on the
  lock screen, because a camera has one user at a time.
- The enable/disable switch covers display-manager services with the `lockscreen_only` rule only. Enabling needs a saved
  enrollment. `sudo` and other services stay with the command line.
- **Limits of this design:** the camera frames come from a process running as the user. Malware already running as that
  user could wait for an approved helper and submit another face. Such malware can also read the typed password, so
  this adds little new risk, but the prompt should only be approved when you opened it.

## 10. Future work

Eye-gaze check (needs an eye-landmark model), stronger liveness (blink/motion challenge, depth or IR checkers), optional daemon entry point, distro packages (.deb/AUR), more adapters.

**Hand gesture as an extra layer.** After face match and liveness pass, the user also shows an enrolled hand pose. A palm
detector and a hand-landmark model give 21 points, compared with the enrolled pose regardless of hand size and position.
- Optional and off by default. Required in addition to the face, never instead of it; any failure falls back to the password.
- It helps against photos and ordinary videos of the user. It does not help against someone who saw or recorded the gesture.
- Start with a prototype outside the unlock path that measures missed and wrongly accepted gestures in good and dim light.
  Begin with one still pose; a sequence of 2-3 poses could follow.
