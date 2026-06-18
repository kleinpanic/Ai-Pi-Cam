# Deployment Guide — systemd Appliance

[Pi-required] This guide installs Ai-Pi-Cam as a systemd service that starts automatically at boot and restarts on failure.

---

## Prerequisites

Before deploying the service, complete these steps in order:

1. [Pi-required] `bash scripts/bootstrap_pi.sh` — apt stack + venv must be in place
2. [implemented-here] `bash scripts/fetch_models.sh` — model file must be present
3. Repo must be cloned at the path you intend to use permanently — the service unit embeds the absolute project root path

---

## Install the systemd Service

[implemented-here]

```bash
bash scripts/deploy_rpi_service.sh
```

The script performs five steps and prints progress for each:

**[1/5] Substitute `__PROJECT_ROOT__`**

The source unit file `config/ai-pi-cam.service` uses `__PROJECT_ROOT__` as a placeholder. The script substitutes the actual absolute project root path using `sed` and writes the result to a temp file. This makes the unit portable — the same unit works at any clone location.

**[2/5] Copy unit to `/etc/systemd/system/ai-pi-cam.service`**

Copies the rendered unit file to `/etc/systemd/system/` (requires sudo).

**[3/5] `daemon-reload`**

Reloads systemd's unit definitions after the copy.

**[4/5] `systemctl enable ai-pi-cam.service`**

Creates the boot-time symlink so the service starts automatically after reboot. Writes to `/etc/systemd/system/multi-user.target.wants/`.

**[5/5] `systemctl start ai-pi-cam.service`**

Starts the service immediately without waiting for a reboot.

The script is idempotent — safe to re-run after updating the config file or changing the project path.

---

## Verify Service

[Pi-required]

```bash
sudo systemctl status ai-pi-cam
```

Expected output: `active (running)`.

```bash
journalctl -u ai-pi-cam -f
```

Follow live logs. Look for startup lines indicating the camera opened and the web server bound.

```bash
systemd-analyze verify /etc/systemd/system/ai-pi-cam.service
```

Should produce no output (no unit file errors).

---

## Reboot Survival

[Pi-required]

After `systemctl enable`, the service starts automatically on every subsequent boot. To verify reboot survival:

```bash
sudo reboot
# ... reconnect via SSH after reboot ...
sudo systemctl status ai-pi-cam
```

Expected: `active (running)` without any manual intervention.

---

## Restart on Failure

[Pi-required]

The unit is configured with:

```ini
Restart=on-failure
RestartSec=5
```

If the process crashes or is killed, systemd waits 5 seconds and restarts it automatically. To test:

```bash
kill $(systemctl show --property MainPID --value ai-pi-cam)
# Wait 5 seconds
sudo systemctl status ai-pi-cam
```

Expected: the service re-enters `active (running)` state.

---

## Headless Operation

[implemented-here]

The service runs headless by default (no display required). Set `runtime.headless: true` in your config file (or via `AIPICAM_CONFIG`) to explicitly disable the local preview window. This is the correct mode for a Pi with no monitor or running under SSH:

```yaml
runtime:
  headless: true
```

With `headless: true`, the MJPEG web live-view at `http://<pi-ip>:8080/` continues to work. Only the local Qt/SDL preview window is suppressed.

The unit file sets `AIPICAM_CONFIG` via `EnvironmentFile=-.env` (the `-` prefix means a missing `.env` is not an error). You can also set `AIPICAM_CONFIG` in `.env` to point at your config:

```bash
echo "AIPICAM_CONFIG=/home/pi/Ai-Pi-Cam/config/config.yaml" >> .env
```

---

## Security — LAN-Only Warning

**The web server binds `0.0.0.0:8080` with NO authentication.** Anyone who can reach the Pi on
port 8080 can view the live feed, change the detection mode, adjust thresholds, and modify HUD
settings without a password.

This is intentional for a single-user LAN appliance and is safe when the Pi is behind a NAT
router on a trusted home or lab network. It is a risk if the Pi is:

- directly internet-facing (public IP or port-forwarded on your router)
- on an untrusted shared network (dorm, office, public WiFi)

**Required before connecting to any non-trusted network:**

Restrict port 8080 to your local subnet with `ufw` (adjust the subnet to match your LAN):

```bash
sudo ufw allow from 192.168.1.0/24 to any port 8080
sudo ufw deny 8080
sudo ufw enable
```

Replace `192.168.1.0/24` with your actual LAN subnet (e.g. `10.0.0.0/8` or `192.168.0.0/24`).
Run `ip route` on the Pi to confirm your subnet if unsure.

**Optional: restrict to localhost only** (SSH tunnel access)

Set in your config to prevent any LAN access and require an SSH tunnel:

```yaml
web:
  host: 127.0.0.1
```

Then access via SSH port forwarding from your workstation:

```bash
ssh -L 8080:localhost:8080 pi@<pi-ip>
```

Browse to `http://localhost:8080/` on your workstation. No LAN clients can connect directly.

---

## Feature Flags (Disabled by Default)

[optional-credentialed] These three features are disabled by default in `config/examples/config.example.yaml`. Enabling any of them requires both setting the flag to `true` in your config AND providing the required credentials in `.env`.

| Feature flag | `features.` key | Default | Requires |
|-------------|----------------|---------|---------|
| Notifications (email/Telegram) | `notifications_enabled` | `false` | SMTP or Telegram credentials in `.env` |
| Cloud upload | `cloud_enabled` | `false` | Cloud storage credentials in `.env` |
| GPIO actions | `gpio_enabled` | `false` | RPi.GPIO installed + wiring |

To opt in to a feature:

1. Set the flag to `true` in your YAML config.
2. Copy `.env.example` to `.env` and fill in the required credentials for that feature.
3. Restart the service: `sudo systemctl restart ai-pi-cam`.

**No secrets are committed to this repository.** `.env` is listed in `.gitignore`. See `.env.example` for the required variable names. [implemented-here]

---

## Unit File Reference

The source unit file is `config/ai-pi-cam.service`. After deployment it is installed at `/etc/systemd/system/ai-pi-cam.service` with the project root path substituted in.

Key unit settings:

| Setting | Value | Effect |
|---------|-------|--------|
| `After=` | `network-online.target` | Service starts only after the network is ready |
| `Restart=` | `on-failure` | Auto-restart on process crash |
| `RestartSec=` | `5` | 5-second delay before restart |
| `EnvironmentFile=` | `-.env` | Loads `.env` if present; non-fatal if absent |
| `ExecStart=` | `.venv/bin/python -m ai_pi_cam` | Runs inside the project venv |
