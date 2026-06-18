#!/usr/bin/env bash
# deploy_rpi_service.sh — Install and enable the ai-pi-cam systemd service.
#
# This script is NOT run automatically. Run it deliberately on the Pi after
# cloning the repo and completing bootstrap_pi.sh. Mirrors bootstrap_pi.sh
# safety style: all sudo usage is explicit and commented.
#
# Idempotent: safe to run again after updating the unit file or project path.
# Re-running performs the same copy + daemon-reload + enable, which is harmless.
#
# Usage:
#   bash scripts/deploy_rpi_service.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

UNIT_SRC="${PROJECT_ROOT}/config/ai-pi-cam.service"
UNIT_NAME="ai-pi-cam.service"
UNIT_DEST="/etc/systemd/system/${UNIT_NAME}"
UNIT_TMP="/tmp/ai-pi-cam.service.tmp"

echo "=== Ai-Pi-Cam service deployment ==="
echo "Project root : ${PROJECT_ROOT}"
echo "Unit source  : ${UNIT_SRC}"
echo "Unit dest    : ${UNIT_DEST}"
echo ""

# Step 1: Substitute __PROJECT_ROOT__ placeholder with the actual project path.
# The source unit file uses __PROJECT_ROOT__ so it works at any clone location.
sed "s|__PROJECT_ROOT__|${PROJECT_ROOT}|g" "${UNIT_SRC}" > "${UNIT_TMP}"
echo "[1/5] Substituted __PROJECT_ROOT__ → ${PROJECT_ROOT}"

# Step 2: Copy the rendered unit to /etc/systemd/system/.
# sudo required — writing to /etc/systemd/system/ is root-only.
sudo cp "${UNIT_TMP}" "${UNIT_DEST}"
rm -f "${UNIT_TMP}"
echo "[2/5] Copied unit to ${UNIT_DEST}"

# Step 3: Reload systemd unit definitions after copy.
# sudo required — daemon-reload reads root-owned unit directories.
sudo systemctl daemon-reload
echo "[3/5] daemon-reload done"

# Step 4: Enable the service to autostart at boot.
# sudo required — systemctl enable writes symlinks in /etc/systemd/system/multi-user.target.wants/.
sudo systemctl enable "${UNIT_NAME}"
echo "[4/5] ${UNIT_NAME} enabled (will start at boot)"

# Step 5: Start the service immediately without waiting for reboot.
# sudo required — systemctl start requires root for system units.
sudo systemctl start "${UNIT_NAME}"
echo "[5/5] ${UNIT_NAME} started"

echo ""
echo "=== Deployment complete ==="
echo "Check status  : sudo systemctl status ${UNIT_NAME}"
echo "Follow logs   : journalctl -u ${UNIT_NAME} -f"
echo "Verify verify : systemd-analyze verify ${UNIT_DEST}"
