#!/usr/bin/env bash
# Create/refresh the dedicated client venv for the VR eval launcher on the NUC.
#
# Kept separate from:
#   * the server's uv .venv (dependency-light, for host_server_yam.py), and
#   * vr-teleop-kit's .venv (whose [relay] extras — aiortc/av/opencv-headless —
#     would clash with pyrealsense2/torch here).
#
# Installs: examples/yam/requirements.txt + bare vr-teleop-kit + i2rt (editable).
# torch is pinned to CPU wheels since the NUC has no NVIDIA GPU (inference runs
# on the 4090 box; the client only talks HTTP).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
VR_KIT="${VR_KIT:-/home/yambox/vr-teleop-kit}"
I2RT="${I2RT:-/home/yambox/i2rt}"
VENV="$ROOT/examples/yam/.venv"

command -v uv >/dev/null || { echo "uv not found on PATH"; exit 1; }

echo "[1/4] venv at $VENV"
uv venv --python 3.11 "$VENV"

echo "[2/4] torch (CPU wheels)"
uv pip install --python "$VENV" torch --index-url https://download.pytorch.org/whl/cpu

echo "[3/4] eval-launcher requirements + bare vr-teleop-kit"
uv pip install --python "$VENV" -r "$ROOT/examples/yam/requirements.txt"
uv pip install --python "$VENV" -e "$VR_KIT"

echo "[4/4] i2rt (YAM CAN/motor driver)"
uv pip install --python "$VENV" -e "$I2RT"

echo "done. client python: $VENV/bin/python"
