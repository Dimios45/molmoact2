#!/usr/bin/env bash
# Create/refresh the dedicated client venv for the VR eval launcher on the NUC.
#
# Kept separate from:
#   * the server's uv .venv (dependency-light, for host_server_yam.py), and
#   * the relay venv under third_party/vr-teleop-kit (whose [relay] extras —
#     aiortc/av/opencv-headless — would clash with pyrealsense2/torch here).
# vr-teleop-kit is vendored in-tree, so no second checkout is needed.
#
# Installs: examples/yam/requirements.txt + bare vr-teleop-kit + i2rt (editable).
# torch is pinned to CPU wheels since the NUC has no NVIDIA GPU (inference runs
# on the 4090 box; the client only talks HTTP).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
VR_KIT="${VR_KIT:-$ROOT/third_party/vr-teleop-kit}"   # vendored; see its VENDORED.md
I2RT="${I2RT:-/home/yambox/i2rt}"
VENV="$ROOT/examples/yam/.venv"

command -v uv >/dev/null || { echo "uv not found on PATH"; exit 1; }

echo "[1/5] venv at $VENV"
uv venv --python 3.11 "$VENV"

echo "[2/5] torch (CPU wheels)"
uv pip install --python "$VENV" torch --index-url https://download.pytorch.org/whl/cpu

echo "[3/5] eval-launcher requirements + bare vr-teleop-kit"
uv pip install --python "$VENV" -r "$ROOT/examples/yam/requirements.txt"
uv pip install --python "$VENV" -e "$VR_KIT"

echo "[4/5] i2rt (YAM CAN/motor driver)"
uv pip install --python "$VENV" -e "$I2RT"

# The relay lives in its own venv on purpose: its extras (fastapi, uvicorn,
# aiortc, av, opencv-python-headless) would sit alongside pyrealsense2 and torch
# in the client env for no benefit, since the launcher never imports the relay.
echo "[5/5] vr-teleop relay venv ($VR_KIT/.venv)"
uv venv --python 3.11 "$VR_KIT/.venv"
uv pip install --python "$VR_KIT/.venv" -e "$VR_KIT[relay]"

# adb is a system dependency, not vendored: it is an architecture-specific
# compiled binary from AOSP, so checking one into the repo would only work on
# x86-64 Linux. It is needed solely to tunnel the Quest to the relay
# (adb reverse tcp:8443 tcp:8443) for the USB transport.
if command -v adb >/dev/null; then
    echo "adb: $(adb version 2>/dev/null | head -1)"
else
    echo "WARNING: adb not found. The Quest USB tunnel needs it:"
    echo "    sudo apt install adb        # Debian/Ubuntu"
    echo "  Without it, use the Wi-Fi transport (USE_TLS=1) instead."
fi

echo "done. client python: $VENV/bin/python"
