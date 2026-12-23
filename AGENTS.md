# AGENTS.md — instructions for AI coding agents (and humans)

This file is the single source of truth for agent rules in this repo. `CLAUDE.md` imports it.

## Project
**bioauth** is a modular face and fingerprint unlock system for Linux, plugged in through PAM (`pam_exec`).
The core is hardware-agnostic. Cameras, face models, template storage and fingerprint backends sit behind
small interfaces, and config picks the concrete classes. See `docs/HLD.md` and `docs/LLD.md`.

- Language: Python ≥ 3.11. Layout: `src/bioauth/{core,face,fingerprint,storage,cli,admin,gui}`, tests in `tests/`.
- Keep it modular, not over-engineered. Add an interface only where implementations really differ between users.
  No DI frameworks, no plugin entry-point systems. Out-of-tree adapters are loaded through `module:Class` in config.
- Code runs as **root inside PAM**. Every failure must fall back to the password (exit non-zero). Never block password auth.

## Privacy rule: no machine-specific information in tracked files

`local-docs/` holds notes about the maintainer's own machine. It is **gitignored and must never be committed**.

Tracked files (code, docs, configs, tests, examples, commit messages) must not contain:
- usernames, real names, email addresses, hostnames, home-directory paths (`/home/<name>/...`)
- device serial numbers, `/dev/v4l/by-id/...` names of real devices, USB vendor:product IDs of the maintainer's hardware
- findings about one specific machine (its distro version, its sensor support status, etc.)

Use placeholders instead: `<user>`, `<hostname>`, `/dev/v4l/by-id/<your-camera>-video-index0`, `<vid:pid>`.
Machine-specific values go in `local-docs/` (e.g. `local-docs/system-profile.md`).

### Mandatory checklist — before every change and before every commit
1. `.gitignore` still has the line `local-docs/`. Never remove or weaken it.
2. `git ls-files local-docs` prints nothing, and `git diff --cached --name-only` lists nothing under `local-docs/`.
   Never use `git add -f` on anything in `local-docs/`.
3. Read through the diff (`git diff --cached`) for machine-specific information as defined above. Replace any you find
   with a placeholder and move the real value into `local-docs/`.
4. The pre-commit hook is active: `git config core.hooksPath` prints `.githooks`.
   If it doesn't, run `git config core.hooksPath .githooks`. Never bypass it with `--no-verify`.

The hook enforces items 1–2 automatically. For item 3, keep your own machine-specific strings (one per line) in
`local-docs/denylist.txt`. When that file exists, the pre-commit hook blocks staged additions and file names that contain
any of them, and the `commit-msg` hook does the same for commit messages. The scan only finds strings you listed, so
still read the diff.

## Other conventions
- Security-sensitive code (PAM entry, PAM file editing, template storage) needs tests. Use fakes from `tests/fakes.py`;
  unit tests must not need a camera, a fingerprint reader or root.
- Never weaken the fail-open-to-password behaviour, file permission checks or root-owned install layout.
- Never commit model weights (`models/*.onnx`) or real face images. `tests/data/private/` is gitignored.
- Commit or push only when the user asks.
