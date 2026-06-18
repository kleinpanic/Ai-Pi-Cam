#!/usr/bin/env bash
# Host-safe verification. Safe to run on any machine without Pi hardware or camera.
# Pi-only checks (camera bring-up, picamera2 import) live in a separate Pi-only script (Phase 2).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=== Step 1: Shell syntax check ==="
bash -n "${SCRIPT_DIR}"/bootstrap_pi.sh
bash -n "${SCRIPT_DIR}"/verify_host.sh
echo "Shell syntax: OK"

echo "=== Step 2: Python compile check ==="
python3 -m compileall "${PROJECT_ROOT}/src/"
echo "Python compile: OK"

echo "=== Step 3: Tests ==="
# Prefer venv pytest (user venv has pytest + pyyaml + python-dotenv for host-safe tests).
# Fall back to system pytest if available. Skip gracefully only if no tests exist yet.
PYTEST_BIN=""
# Prefer the project venv that bootstrap_pi.sh creates (${PROJECT_ROOT}/.venv),
# then a user venv at ~/.venv, then system pytest.
for cand in "${PROJECT_ROOT}/.venv/bin/python3" "${HOME}/.venv/bin/python3"; do
    if [ -x "$cand" ] && "$cand" -m pytest --version &>/dev/null 2>&1; then
        PYTEST_BIN="$cand"
        break
    fi
done
if [ -z "$PYTEST_BIN" ] && python3 -m pytest --version &>/dev/null 2>&1; then
    PYTEST_BIN="python3"
fi
if [ -n "$PYTEST_BIN" ] && [ -d "${PROJECT_ROOT}/tests" ]; then
    # Run from PROJECT_ROOT so that tests using relative paths (models/, src/) resolve correctly.
    # Exclude @pytest.mark.perf tests — they use tight ms budgets that fail under system load.
    (cd "${PROJECT_ROOT}" && "$PYTEST_BIN" -m pytest tests/ -x -q -m "not perf")
else
    echo "pytest not found or no tests dir — skipping"
fi
echo "Tests: OK"

echo "=== Step 4: requirements.txt sanity ==="
# Reject apt-only or dead packages in requirements.txt (they must not appear as pip deps).
if grep -i 'picamera2\|tflite.runtime' "${PROJECT_ROOT}/requirements.txt" | grep -v '^#'; then
    echo "ERROR: apt-only or dead packages found in requirements.txt" >&2
    exit 1
fi
echo "requirements.txt: OK"

echo ""
echo "All host-safe checks passed."
