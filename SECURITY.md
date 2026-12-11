# Security policy

## Threat model in brief

- bioauth runs as **root** inside PAM. Its code, models and config must be root-owned and not writable by users.
- Face recognition on RGB cameras can be spoofed with photos or video. Use it as a convenience feature (default:
  lock screen only). IR cameras and liveness checks reduce, but do not remove, this risk.
- bioauth must never prevent password authentication. Any failure exits non-zero, and PAM falls through.
- Face templates are embeddings (not images), stored root-only under `/var/lib/bioauth`.

## Reporting a vulnerability

Please report security issues privately through GitHub's "Report a vulnerability" (Security Advisories) on this
repository, not in public issues. Include affected versions, configuration and reproduction steps.
