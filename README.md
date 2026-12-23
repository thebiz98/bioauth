# bioauth

Modular **face and fingerprint unlock for Linux**, through PAM.

bioauth is a scaffold you adapt to your own machine. Cameras, face models, template storage and fingerprint
backends sit behind small interfaces, and one config file picks the implementations. Clone it, point the config at
your hardware, enroll, and enable it for the PAM services you choose.

See [`docs/HLD.md`](docs/HLD.md) for the design, [`docs/LLD.md`](docs/LLD.md) for modules, config keys and
behaviour in detail, and [`docs/RECOVERY.md`](docs/RECOVERY.md) if you get locked out.

## What you get

- **Face unlock** with three layers that all must pass: a **detector** finds exactly one usable face (YuNet), an
  **embedder** matches it to your enrolled face (SFace), and a **liveness checker** (MiniFASNet) scores the same
  frames to tell a live face from a photo. Frames are also gated on brightness, face size and head pose.
  Works with any V4L2 camera, built-in or USB.
- **Fingerprint unlock** (optional) through fprintd, for any sensor libfprint supports.
- **Face and fingerprint together:** they run in parallel and the first match unlocks, or require both (`mode = "all"`).
- **Policy per PAM service:** `lockscreen_only` (only for a locked local graphical session) or `allow`. Services not
  listed are disabled. Remote sessions and root are skipped by default.
- **A window** (`bioauth gui`) for guided enrollment, Test unlock, settings and the on/off switch
  (see [The window](#the-window-bioauth-gui)).
- **Tools**: `bioauth doctor` (check the system, write a starter config), `enroll`, `list`, `remove`, `test`
  (full pipeline without PAM, with per-frame diagnostics), `pam enable/disable/status`.
- **Extension points** for every part (camera, detector, embedder, liveness, template store, fingerprint) through
  `type = "module:Class"` in the config.
- **Safe by design**: any failure falls back to the password; root-owned install; syslog audit lines without
  embeddings or images.

## ⚠️ Security notice

- Face recognition on a normal **RGB webcam is not strong security**. A liveness (anti-spoofing) check is on by
  default. It blocks ordinary photos, makes phone or tablet video harder but not impossible, and does not stop masks
  or targeted attacks (see [Liveness](#liveness-anti-spoofing)). Treat face unlock as a convenience. That's why the
  default enables it **only for the lock screen**.
- The password always keeps working. If bioauth fails, times out or crashes, PAM falls through to the password prompt.
- Logging in with a face or fingerprint does **not** unlock GNOME Keyring/KWallet. They need your password at login.

## Requirements

- Linux with PAM and systemd-logind.
- A V4L2 webcam (an IR camera works better) and/or a libfprint-supported fingerprint reader
  (check `fprintd-list <user>`).

Installed automatically into the venv by `install.sh` (from `pyproject.toml`): `numpy`, `opencv-python-headless`,
`PySide6-Essentials` and `tomlkit` for the window (not with `--no-gui`), and `jeepney` with `--with-fingerprint`.

System packages you install yourself (the installer never runs apt or dnf; it checks for them and lists what is missing):
Python ≥ 3.11 with the venv module, `curl` or `wget`, `sha256sum` (coreutils), `loginctl` (systemd), and `pamtester`
(recommended, for dry runs). `v4l-utils` and `fprintd` are optional (`fprintd` is required for `--with-fingerprint`).
The window also needs `pkexec` (polkit) for its protected actions; the installer warns if it is missing.

```bash
# Debian / Ubuntu
sudo apt install python3 python3-venv curl coreutils pamtester     # optional: v4l-utils fprintd
# Fedora
sudo dnf install python3 curl coreutils pamtester                  # optional: v4l-utils fprintd
# Arch (pamtester is in the AUR)
sudo pacman -S python curl coreutils                               # optional: v4l-utils fprintd
```

The first install also needs internet access to PyPI and GitHub (models), and about 550 MB of disk in `/opt/bioauth`
(about 300 MB with `--no-gui`).

## Quick start

```bash
git clone <repo-url> bioauth && cd bioauth
sudo ./scripts/install.sh                 # root-owned venv in /opt/bioauth + models (checksum-verified) + window
sudo bioauth doctor --write-config        # detect hardware -> /etc/bioauth/config.toml
                                          # review the camera order in /etc/bioauth/config.toml
sudo bioauth enroll face                  # capture your face
sudo bioauth test                         # try the full pipeline without PAM
sudo bioauth pam enable gdm-password      # enable on the lock screen (GNOME/GDM)
```

Keep a root shell open while testing, and do a dry run with `pamtester` before relying on the lock screen
(see [`docs/RECOVERY.md`](docs/RECOVERY.md)). After `doctor --write-config` you can do the rest (enroll, test, enable)
in [the window](#the-window-bioauth-gui) instead.

| `install.sh` option | Effect |
|---|---|
| (none) | Command line and window |
| `--no-gui` | Command line only, about 250 MB smaller. Also removes the window from an earlier install |
| `--with-fingerprint` | Adds fprintd support; combines with the above |

The installer links `bioauth` into `/usr/local/sbin` (so `sudo bioauth ...` works) and, with the window, into
`/usr/local/bin` (so `bioauth gui` works for a normal user).
Remove everything with `sudo ./scripts/uninstall.sh` (`--purge` also deletes config and enrolled templates).

Undo at any time with `sudo bioauth pam disable --all`. If you ever get locked out, see [`docs/RECOVERY.md`](docs/RECOVERY.md).

## The window (`bioauth gui`)

Open **Face unlock settings** from the application menu, or run `bioauth gui` as your normal user (not with `sudo`).
The config must exist first (`sudo bioauth doctor --write-config`).

- **Guided enrollment:** a green box follows your face while it asks for a few head poses. Amber boxes mean more than
  one face is in view, and capture pauses.
- **Live liveness reading:** the label on the box reads e.g. `Face 0.94 · Liveness 0.72 (needs 0.95)`. `Face` is how
  sure the detector is that it sees a face, not that it is yours. The box is amber while liveness is too low. Use it to
  find better light. It moves around, so one good reading is no promise.
- **Test unlock:** runs the real face check without touching PAM, and shows both the match and the
  liveness score, on the box and in the result.
- **Settings:** edits the tuning values in the config. What decides *who and what* can unlock (models, policy rules,
  liveness on or off) is shown read-only; change it in the file.
- **Enable/disable switch:** for display-manager lock screens with the `lockscreen_only` rule. `sudo` and other
  services stay with the command line.
- **Doctor:** the same report as `bioauth doctor`.

It opens without a password and asks for the administrator password on the first protected action (saving, enrollment
status, Test unlock, the switch). It releases the camera when it loses focus or is hidden, so that the lock screen can
use it. A config with a `polkit-1` rule blocks the protected actions, because a face could then approve changes to
face unlock. It needs about 250 MB on disk; skip it with `install.sh --no-gui`.

## Commands

All commands except `doctor`, `gui` and `pam status` need root. `--config <file>` (or `BIOAUTH_CONFIG`) selects another
config for the CLI only; `bioauth-pam` always reads `/etc/bioauth/config.toml`. `--user` defaults to the user who ran
`sudo`. Exit code: 0 success, 1 failure or not matched, 2 error.

| Command | What it does |
|---|---|
| `bioauth doctor [--write-config [--force]]` | Report tools, login sessions, cameras, model checksums, fprintd, display managers, config and store permissions, liveness state, and what the window needs. `--write-config` writes `/etc/bioauth/config.toml` (root; refuses to overwrite without `--force`) |
| `bioauth gui` | Open [the window](#the-window-bioauth-gui). Run as your normal user |
| `bioauth enroll face [--user U] [--add]` | Capture 8 face samples (embeddings only, no images). `--add` appends them to the existing set; at most 24 are kept (the first enrollment always stays, the oldest added samples are dropped) |
| `bioauth enroll finger [--user U]` | Runs `fprintd-enroll` |
| `bioauth list` | Enrolled users, sample counts and batches |
| `bioauth remove face [--user U]` | Delete a user's face template |
| `bioauth test [--user U] [--service S] [--frames]` | Run the full pipeline without PAM. Prints the policy decision, liveness setting and result. `--frames` prints one line per frame (yaw, pitch, face ratio, score or the rejecting gate, and the liveness score) |
| `bioauth pam enable <service>` | Add the bioauth block to `/etc/pam.d/<service>` (backup kept as `<service>.bioauth.bak`) |
| `bioauth pam disable <service> \| --all` | Remove the block |
| `bioauth pam status [<service> \| --all]` | Show whether a service is enabled, or list the enabled ones |

## Configuration

See [`config/config.example.toml`](config/config.example.toml). The most common edits:

| You have… | Change |
|---|---|
| A different or extra camera | `face.camera.devices` (ordered list of `/dev/v4l/by-id/...` paths) |
| A supported fingerprint reader | `fingerprint.enabled = true` |
| A desktop that does not set logind `LockedHint` on lock (see `bioauth doctor`) | `policy.require_locked = false` (weaker: any local graphical session unlocks) |
| Real faces rejected as spoofs, or photos getting through | `face.liveness.threshold` (see [Liveness](#liveness-anti-spoofing)) |
| An IR camera | its device path, or your own `FrameSource` class. The built-in liveness models expect colour frames, so also use your own `LivenessChecker`, or `face.liveness.enabled = false` (weaker) |
| KDE / LightDM | add `sddm` / `lightdm` under `[policy.services]` |
| Faces matching when turned away, or from too far | tighten `face.max_yaw`, `face.pitch_min` / `face.pitch_max` (head-pose gate) and raise `face.min_face_ratio` (minimum face width as a fraction of the frame). Tune `face.match_threshold` (default 0.50) with `sudo bioauth test --frames`, which prints yaw, pitch, face ratio and score per frame |

## Liveness (anti-spoofing)

After a face matches, bioauth also checks that the same frames look like a live face. The check is on by default
(a config without a `[face.liveness]` section has it on; only `enabled = false` turns it off). Face unlock then runs
three layers in order: the detector finds one face, the embedder matches it to you, and the liveness checker scores
the matching frames. All three must pass. If the score is below `threshold`, bioauth starts over with fresh frames,
and after `max_failures` rounds it gives up and the password prompt appears. A missing model or an error in the
checker also means the password, never a skipped check.

The built-in checker is MiniFASNet (two small ONNX models; the lower of the two scores counts, averaged over the
frames). It needs a colour camera and fits the default 4 second budget at normal frame rates.

**Honest limits.** It blocks ordinary photos. It makes phone or tablet video harder, but not impossible. It does not
stop masks or a targeted attack. It is still a convenience feature, so keep it lock-screen-only.

### Tuning

```bash
sudo bioauth test --frames     # per-frame gates and, once frames match, the liveness score
```

Run it a few times with your real face (normal and dim light), then while holding up a photo of yourself. The
liveness score (1.0 = live) is in the detail line as `live=...`, and `cam=...` is the camera used
(1 = first in `devices`). If your own face scores low, try better light, a
face closer to the camera or a higher `face.camera` resolution, or lower `threshold` a little. If a photo scores
high, raise `threshold` (stricter). `frames` and `max_failures` set how many frames are scored and how many rounds are
tried. Keep `timeout_seconds` large enough for them.

### Your own checker

Any class with a `score` method works, with no inheritance. It gets the matching frames with their face boxes and
returns 1.0 for live down to 0.0 for fake:

```python
# mypkg/liveness.py
class MyLiveness:
    def __init__(self, strictness: float = 1.0):      # options come from [face.liveness]
        self.strictness = strictness

    def score(self, samples):                         # samples: [(frame, FaceBox), ...]; frame is BGR uint8
        return 1.0 if looks_live(samples) else 0.0    # NaN or outside 0..1 is treated as an error
```

```toml
[face.liveness]
type = "mypkg.liveness:MyLiveness"
strictness = 2.0
```

The three layers are applied in this order for any adapters you plug in, but the quality of a custom model is its
author's responsibility. Infrared cameras may need their own checker, or `enabled = false` (a weaker setup).

## Extending

Every component is chosen in the config by `type`: a built-in name, or `"module:Class"` for your own class
(it must be importable by root, so install it into `/opt/bioauth/venv`). The other keys of the section are passed to
the constructor as keyword arguments. Classes need no inheritance; they only need the methods of the interface in
[`src/bioauth/core/interfaces.py`](src/bioauth/core/interfaces.py).

| Section | Interface | Built-in `type` values |
|---|---|---|
| `[face.camera]` | `FrameSource` | `opencv` (V4L2), `replay` (images or a video file, for tests) |
| `[face.detector]` | `FaceDetector` | `yunet` |
| `[face.embedder]` | `FaceEmbedder` | `sface` |
| `[face.liveness]` | `LivenessChecker` | `minifasnet` |
| `[face.store]` | `TemplateStore` | `file` |
| `[fingerprint]` | `Modality` | `fprintd` |

```toml
[face.camera]
type = "mypkg.cameras:IrCamera"
device = "/dev/v4l/by-id/<your-ir-camera>-video-index0"   # passed to IrCamera(device=...)
```

A bad class reference or option is a config error, and the attempt falls back to the password. See
[`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/LLD.md`](docs/LLD.md) (section 3) for the exact signatures.

## Troubleshooting

- **Run `sudo bioauth doctor` first.** It shows missing tools, models with a bad checksum, the camera list, your
  login sessions and whether liveness is on.
- **Face unlock never starts on the lock screen:** check `sudo bioauth pam status gdm-password`, and that the service
  is listed in `[policy.services]`. `sudo bioauth test --service gdm-password` prints the policy decision. For
  `lockscreen_only` the doctor's session lines must show `Remote=no`, a graphical `Type` and `LockedHint=yes`
  while locked; if your desktop never sets `LockedHint`, set `policy.require_locked = false` (weaker).
- **Your face is rejected:** run `sudo bioauth test --frames`. The rejecting gate is printed per frame (`dark`,
  `noface`, `multi`, `small`, `pose`) along with the match score and the liveness score. Fix light, distance or
  angle first, then `match_threshold`, the pose limits or `face.liveness.threshold`.
- **"model changed, re-enroll":** the embedder model differs from the one used at enrolment. Run `enroll face` again.
- **Camera busy or missing:** bioauth reports it and falls back to the password. Check the device path with
  `bioauth doctor`. Another program may be using the camera.
- **The window shows no password prompt:** check that `pkexec` is installed and that your desktop runs a polkit
  agent (GNOME and KDE do; bare window managers often do not). The prompt is only offered to the active local session,
  not over SSH. `bioauth doctor` shows whether the polkit action is installed; if not, run `install.sh` again.
- **The window says the camera is busy:** another program holds it (a video call, a browser tab, or `bioauth test`
  in a terminal). Close it, then press Retry.
- **The window does not open ("PySide6 ...", `libEGL`, `xcb`):** a system library is missing. On Debian/Ubuntu:
  `sudo apt install libegl1 libgl1 libxkbcommon0 libfontconfig1 libdbus-1-3 libxcb-cursor0`. To see the failing
  library, run `/opt/bioauth/venv/bin/python -c 'from PySide6 import QtWidgets'`.
- **Logs:** one line per attempt in the journal (`journalctl -t bioauth`) with decision, modality, outcome, score and
  counters, never embeddings or images.
- **Locked out or PAM broken:** [`docs/RECOVERY.md`](docs/RECOVERY.md).

## Upgrading

After a distribution or Python upgrade, or after pulling a new version, run `sudo ./scripts/install.sh` again. The
venv in `/opt/bioauth/venv` is tied to the Python version it was built with, so it must be rebuilt. The installer keeps
the old venv until the new one works. Your config (`/etc/bioauth`) and enrolled faces (`/var/lib/bioauth`) are
kept, and the PAM line still points at the same path, so nothing needs re-enabling. Run `sudo bioauth doctor`
afterwards. New config options have defaults, so an old config keeps working; compare it with
[`config/config.example.toml`](config/config.example.toml). If the embedder model changes you must enrol again.

## Uninstall

`sudo ./scripts/uninstall.sh` disables every PAM hook first (it stops if that fails), then removes `/opt/bioauth`,
the `bioauth` links, the window's polkit action and its menu entry. Config and templates stay unless you pass `--purge`.

## License

MIT. See [`LICENSE`](LICENSE). Model weights are downloaded separately under their own licenses
(YuNet: MIT, SFace: Apache-2.0, MiniFASNet: Apache-2.0, from
[Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing), ONNX export by
[yakhyo/face-anti-spoofing](https://github.com/yakhyo/face-anti-spoofing)).
