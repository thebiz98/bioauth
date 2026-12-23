# Recovery: getting back in if PAM is misconfigured

bioauth is designed to fall through to your password on any failure. Still, editing PAM files is risky.
**While testing, always keep a root shell open in another terminal** (`sudo -i`).

## Quick undo (you can still get root)

```bash
sudo bioauth pam disable --all
```

This removes only the `# >>> bioauth` … `# <<< bioauth` blocks. To restore the original files instead:

```bash
sudo cp /etc/pam.d/<service>.bioauth.bak /etc/pam.d/<service>
```

If the window still works, its enable/disable switch also turns face unlock off. Don't rely on it for recovery: it
needs a graphical session and polkit. The steps below, from a text console, are the real way back.

## Manual undo (bioauth itself is broken)

Edit `/etc/pam.d/<service>` as root and delete the lines between and including `# >>> bioauth` and `# <<< bioauth`.

## You can't log in graphically

1. Switch to a text console: `Ctrl+Alt+F3`, then log in with your password. Text-console `login` is not touched
   unless you enabled it.
2. Run the quick or manual undo above.
3. Return to the graphical session with `Ctrl+Alt+F1`/`F2` (it depends on the distribution).

## You can't get root at all

1. Reboot. In the GRUB menu choose **Advanced options → recovery mode → root shell**
   (or add `systemd.unit=rescue.target` to the kernel command line).
2. Remount read-write if needed: `mount -o remount,rw /`.
3. Restore the `.bioauth.bak` file or remove the marked block, then reboot.

## Safe testing workflow

1. Create a throwaway service: `/etc/pam.d/bioauth-test` containing only the bioauth line followed by
   `auth required pam_deny.so`.
2. Add `bioauth-test = "allow"` under `[policy.services]` in `/etc/bioauth/config.toml` (a service that is not listed is
   ignored). Use a normal user, because root is refused by default.
3. `sudo pamtester bioauth-test <user> authenticate`
4. Only after this works, remove the test rule and enable bioauth on a real service.
