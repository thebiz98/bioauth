@AGENTS.md

## Reminder for Claude Code
Before making any change, and again before any commit, run the **mandatory checklist** in AGENTS.md:
`local-docs/` stays in `.gitignore` and is never staged, the diff has no machine-specific information
(usernames, hostnames, serials, device paths: use placeholders), and `core.hooksPath` is `.githooks`.
