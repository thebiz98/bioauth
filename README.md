# bioauth

Modular **face and fingerprint unlock for Linux**, through PAM.

bioauth is a scaffold you adapt to your own machine. Cameras, face models, template storage and fingerprint
backends sit behind small interfaces, and one config file picks the implementations. Clone it, point the config at
your hardware, enroll, and enable it for the PAM services you choose.

> **Status:** design phase. See [`docs/HLD.md`](docs/HLD.md) and [`docs/LLD.md`](docs/LLD.md).
> The commands below describe the planned interface.

## ⚠️ Security notice

- Face recognition on a normal **RGB webcam can be fooled by a photo** of you. Treat it as a convenience, not as
  strong security. That's why the default enables it **only for the lock screen**.
- The password always keeps working. If bioauth fails, times out or crashes, PAM falls through to the password prompt.
- Logging in with a face or fingerprint does **not** unlock GNOME Keyring/KWallet. They need your password at login.

## Features (planned)

- Face unlock with any V4L2 camera (built-in or USB), using OpenCV YuNet + SFace (permissive licenses, no dlib).
- Fingerprint through **fprintd** for any sensor supported by libfprint.
- Face and fingerprint run in parallel, and whichever succeeds first unlocks. Optional "require both" mode.
- Per-PAM-service policy: `lockscreen_only`, `allow` or disabled. Remote sessions and root are skipped by default.
- `bioauth doctor` detects your cameras, fingerprint readers and PAM services and writes a starter config.
- Plug in your own camera, model or sensor class with `type = "yourpkg.module:YourClass"`, without forking the core.

## Requirements

- Linux with PAM and systemd-logind.
- A V4L2 webcam (an IR camera works better) and/or a libfprint-supported fingerprint reader
  (check `fprintd-list <user>`).

Installed automatically into the venv by `install.sh` (from `pyproject.toml`): `numpy`, `opencv-python-headless`,
and `jeepney` with `--with-fingerprint`.

System packages you install yourself (the installer never runs apt or dnf; it checks for them and lists what is missing):
Python ≥ 3.11 with the venv module, `curl` or `wget`, `sha256sum` (coreutils), `loginctl` (systemd), and `pamtester`
(recommended, for dry runs). `v4l-utils` and `fprintd` are optional (`fprintd` is required for `--with-fingerprint`).

```bash
# Debian / Ubuntu
sudo apt install python3 python3-venv curl coreutils pamtester     # optional: v4l-utils fprintd
# Fedora
sudo dnf install python3 curl coreutils pamtester                  # optional: v4l-utils fprintd
# Arch (pamtester is in the AUR)
sudo pacman -S python curl coreutils                               # optional: v4l-utils fprintd
```

The first install also needs internet access to PyPI and GitHub (models), and about 300 MB of disk in `/opt/bioauth`.

## Quick start

```bash
git clone <repo-url> bioauth && cd bioauth
sudo ./scripts/install.sh                 # root-owned venv in /opt/bioauth + models (checksum-verified)
sudo bioauth doctor --write-config        # detect hardware -> /etc/bioauth/config.toml
                                          # review the camera order in /etc/bioauth/config.toml
sudo bioauth enroll face                  # capture your face
sudo bioauth test                         # try the full pipeline without PAM
sudo bioauth pam enable gdm-password      # enable on the lock screen (GNOME/GDM)
```

Keep a root shell open while testing, and do a dry run with `pamtester` before relying on the lock screen
(see [`docs/RECOVERY.md`](docs/RECOVERY.md)). Add `--with-fingerprint` to `install.sh` for fprintd support.
Remove everything with `sudo ./scripts/uninstall.sh` (`--purge` also deletes config and enrolled templates).

Undo at any time with `sudo bioauth pam disable --all`. If you ever get locked out, see [`docs/RECOVERY.md`](docs/RECOVERY.md).

## Configuration

See [`config/config.example.toml`](config/config.example.toml). The most common edits:

| You have… | Change |
|---|---|
| A different or extra camera | `face.camera.devices` (ordered list of `/dev/v4l/by-id/...` paths) |
| An IR camera | its device path, or your own `FrameSource` class |
| A supported fingerprint reader | `fingerprint.enabled = true` |
| A desktop that does not set logind `LockedHint` on lock (see `bioauth doctor`) | `policy.require_locked = false` (weaker: any local graphical session unlocks) |
| KDE / LightDM | add `sddm` / `lightdm` under `[policy.services]` |
| Faces matching when turned away, or from too far | tighten `face.max_yaw`, `face.pitch_min` / `face.pitch_max` (head-pose gate) and raise `face.min_face_ratio` (minimum face width as a fraction of the frame). Tune `face.match_threshold` (default 0.50) with `sudo bioauth test --frames`, which prints yaw, pitch, face ratio and score per frame |

## Extending

Implement one of the interfaces in `src/bioauth/core/interfaces.py` (`FrameSource`, `FaceDetector`, `FaceEmbedder`,
`TemplateStore`, `Modality`) and reference it from the config. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

MIT. See [`LICENSE`](LICENSE). Model weights are downloaded separately under their own licenses
(YuNet: MIT, SFace: Apache-2.0).
