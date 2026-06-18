---
topic: Headless operation, systemd autostart, and service deployment patterns
checked: 2026-06-17
confidence: HIGH
requirement: DOC-04
---

<!-- [DOC-04] -->

## Summary

The appliance runs as a systemd service that survives reboots. Two design requirements shape the
unit file: it must start after network and camera are available, and it must default to headless
mode (no display required) so it works over SSH. The deploy script substitutes the project root
path into the unit file at install time, making it portable to any clone location.

## Key Findings

- **systemd ordering**: `After=network-online.target` (with `Wants=network-online.target`) prevents
  the MJPEG server from racing against interface bring-up. Without this, the service may start,
  fail to bind the web port, and log-loop unnecessarily.
- **Restart policy**: `Restart=on-failure` + `RestartSec=5` — gives watchdog-style recovery if
  the camera device is briefly unavailable at boot. Retry after 5s is sufficient for the OV5647
  init time.
- **EnvironmentFile**: `EnvironmentFile=-.env` (dash prefix) makes a missing `.env` non-fatal.
  The app runs on defaults when `.env` is absent; the dash prevents a "file not found" failure
  that would otherwise stop the unit from starting.
- **Path substitution**: the unit file uses `__PROJECT_ROOT__` as a placeholder for
  `WorkingDirectory=` and `ExecStart=`. `scripts/deploy_rpi_service.sh` replaces it with the
  actual clone path via `sed` at deploy time — no hardcoded paths in the committed unit file.
- **Headless flag switches the preview backend**, not just window visibility. Setting
  `runtime.headless: true` must activate the `null` preview backend (no QtGL/DRM), not merely
  suppress `cv2.imshow`. Running QtGL/DRM with no display attached (`DISPLAY` unset) crashes with
  `Could not connect to display`. Over SSH with no DISPLAY set, the preview backend check is:
  ```python
  if not settings.headless and os.environ.get("DISPLAY"):
      # show cv2 window
  ```
- **User and permissions**: run the service as the Pi user (not root); add the user to the `video`
  group if the camera device (`/dev/video0`) is not accessible. Do not run as root to paper over
  permission errors.
- **Service defaults to headless**: the committed unit file sets `AIPICAM_HEADLESS=1` in the
  `[Service]` environment so a fresh install is always headless-safe out of the box.
- **Post-install steps**: `systemctl daemon-reload && systemctl enable --now ai-pi-cam`. Use
  `systemctl enable` (not just `start`) so the service persists across reboots.
- **Verify with a full reboot**: `systemctl start` does not test boot-time ordering. A full
  reboot + `journalctl -u ai-pi-cam` is the only way to confirm `After=network-online.target`
  and camera timing work correctly.

## Sources

- `.planning/research/PITFALLS.md` pitfall #8 — systemd ordering / headless-preview crash, `After=network-online.target`, user group (HIGH)
- `.planning/STATE.md` Phase 7 execution decisions — `EnvironmentFile=-.env`, `Restart=on-failure`, `RestartSec=5`, `__PROJECT_ROOT__` sed substitution (HIGH)
- `.planning/phases/07-systemd-appliance-feature-flag-stubs/` PLAN and SUMMARY artifacts — deploy script pattern, unit file structure (HIGH)
- `scripts/deploy_rpi_service.sh` — path substitution via sed (in project repo, 2026-06-17)
