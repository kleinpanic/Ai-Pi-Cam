#!/usr/bin/env bash
# Pi-only / camera-required. Not safe to run off-Pi.
# Run AFTER scripts/bootstrap_pi.sh completes.
#
# Three ordered, fail-loud checks:
#   CHECK 1: rpicam-hello detects the OV5647 sensor
#   CHECK 2: picamera2 imports inside the project venv
#   CHECK 3: picamera2 captures a 640x480 JPEG still and asserts it is a valid non-empty image
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_PYTHON="${PROJECT_ROOT}/.venv/bin/python3"

echo "=== CHECK 1: rpicam-hello camera detection ==="
if ! RPICAM_OUT=$(rpicam-hello --list-cameras 2>&1); then
    echo "ERROR: rpicam-hello failed. Is the camera ribbon cable connected? Is the Pi fully booted?" >&2
    exit 1
fi
echo "${RPICAM_OUT}"
if ! echo "${RPICAM_OUT}" | grep -qi 'ov5647'; then
    echo "ERROR: OV5647 sensor not found in rpicam-hello output." >&2
    echo "  Expected: a line containing 'ov5647'" >&2
    echo "  Got: see above output" >&2
    echo "  Check: /boot/firmware/config.txt has camera_auto_detect=1" >&2
    exit 1
fi
echo "CHECK 1: OV5647 detected — OK"

echo ""
echo "=== CHECK 2: picamera2 import in project venv ==="
if ! "${VENV_PYTHON}" -c "from picamera2 import Picamera2; print('picamera2 import ok')" 2>/dev/null; then
    echo "ERROR: picamera2 not found in the project venv." >&2
    echo "  Run scripts/bootstrap_pi.sh (Stage 1: sudo apt) first, then retry." >&2
    exit 1
fi
echo "CHECK 2: picamera2 import — OK"

echo ""
echo "=== CHECK 3: picamera2 still capture (640x480) ==="
OUT_DIR="${TMPDIR:-/tmp}"
OUTFILE="${OUT_DIR}/check_camera_$(date +%Y%m%d_%H%M%S).jpg"

"${VENV_PYTHON}" - "${OUTFILE}" <<'PYEOF'
import sys, os, time
from picamera2 import Picamera2

out_path = sys.argv[1]
cam = Picamera2()
cfg = cam.create_still_configuration(main={"size": (640, 480)})
cam.configure(cfg)
cam.start()
time.sleep(2)
cam.capture_file(out_path)
cam.stop()
cam.close()

with open(out_path, "rb") as f:
    header = f.read(2)
size = os.path.getsize(out_path)

if header != b'\xff\xd8':
    print(f"ERROR: {out_path} is not a valid JPEG (magic bytes: {header.hex()})", file=sys.stderr)
    sys.exit(1)
if size <= 4096:
    print(f"ERROR: {out_path} is suspiciously small ({size} bytes) — capture may have failed", file=sys.stderr)
    sys.exit(1)

print(f"Captured: {out_path} ({size} bytes)")
PYEOF

echo "Still saved — inspect at: ${OUTFILE}"
echo "CHECK 3: still capture + JPEG validation — OK"

echo ""
echo "=== All camera checks passed. ==="
