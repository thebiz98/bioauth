# Security policy

## Threat model in brief

- bioauth runs as **root** inside PAM. Its code, models and config must be root-owned and not writable by users.
- Face recognition on RGB cameras can be spoofed with photos or video. Use it as a convenience feature (default:
  lock screen only). IR cameras and liveness checks reduce, but do not remove, this risk.
- bioauth must never prevent password authentication. Any failure exits non-zero, and PAM falls through.
- Face templates are embeddings (not images), stored root-only under `/var/lib/bioauth`.
- The window (`bioauth gui`) runs as the user. Its protected actions go to `bioauth gui-helper`, which runs as root
  through `pkexec` after an administrator password, accepts a fixed list of commands and checks each one. It is extra
  attack surface; `install.sh --no-gui` leaves out the window and the polkit action. Camera frames for enrollment come
  from the user's process, so malware already running as that user could wait for an approved helper and submit
  another face.

## Reporting a vulnerability

Please report security issues privately through GitHub's "Report a vulnerability" (Security Advisories) on this
repository, not in public issues. Include affected versions, configuration and reproduction steps.
