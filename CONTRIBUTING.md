# Contributing to bioauth

## Setup

```bash
git config core.hooksPath .githooks     # REQUIRED: enables the privacy pre-commit hook
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev,gui]'
QT_QPA_PLATFORM=offscreen pytest
```

Use `uv venv && uv pip install -e '.[dev,gui]'` if you prefer uv. Without the `gui` extra the window tests are skipped. Tests marked `-m models` need the real models:
run `scripts/fetch_models.sh models/` first, then `pytest -m models`.

The development venv is for tests only. A real install that PAM uses must be root-owned (`scripts/install.sh`).

## Privacy rule

Never commit information about your own machine: usernames, hostnames, home paths, device serials,
real `/dev/v4l/by-id/...` names. Use placeholders (`<user>`, `<your-camera>`). Keep personal notes in `local-docs/`,
which is gitignored. The pre-commit hook blocks files from `local-docs/`. If you list your own identifiers in
`local-docs/denylist.txt`, the hooks also block commits whose diff or message contains them. See
[`AGENTS.md`](AGENTS.md).

## Adding an adapter

1. Pick the interface in `src/bioauth/core/interfaces.py`:
   - new camera type → `FrameSource`
   - new face detector / recognition model → `FaceDetector` / `FaceEmbedder` (give it a unique `model_id`)
   - new template backend → `TemplateStore`
   - new biometric or vendor SDK → `Modality`
2. Implement it as a plain class. `Protocol`s need no inheritance. Constructor keyword arguments come from the config section.
3. Either register a short name in `core/registry.py` (in-tree), or use `type = "yourpkg.module:YourClass"` (out-of-tree).
4. Follow the modality contract: check the `cancel` event and the deadline regularly, release devices in `finally`, and
   never raise from `authenticate()`. Return an `AuthResult` instead.
5. Add tests using `tests/fakes.py`. Unit tests must not need hardware or root.

## Pull requests

- Keep changes small and focused. Don't add interfaces or frameworks unless a second implementation needs them.
- Security-sensitive areas (PAM entry, PAM file editing, storage, policy) need tests for failure paths.
- Run through the checklist in `AGENTS.md` before opening a PR.
