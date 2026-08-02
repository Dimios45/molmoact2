#!/usr/bin/env bash
# STAGE 1 — teleop-only sim, in ONE terminal. No hardware, no CAN, no 4090,
# no cameras. Validates that the Quest maps sanely to the arm.
#
# Starts the relay + (optional) MuJoCo viewer windows in the background, wires
# up the USB tunnel, then runs the launcher in the foreground. Ctrl-C the
# launcher and everything else is cleaned up automatically.
#
#   examples/yam/run/sim_teleop.sh          # with viewer windows
#   VIEW=0 examples/yam/run/sim_teleop.sh   # no viewer windows
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
VR_KIT="${VR_KIT:-$ROOT/third_party/vr-teleop-kit}"   # vendored in-tree
export YAM_XML="${YAM_XML:-/home/yambox/i2rt/i2rt/robot_models/arm/yam/yam.xml}"

CLIENT_PY="$ROOT/examples/yam/.venv/bin/python"
RELAY_BIN="$VR_KIT/.venv/bin/vr-teleop-relay"
VIEW_PY="$VR_KIT/.venv/bin/python"
LOG=/tmp/molmoact-sim
mkdir -p "$LOG"

pids=()
cleanup() { echo; echo "shutting down relay/viewers..."; for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM

echo "[1/4] relay (background, log: $LOG/relay.log)"
"$RELAY_BIN" >"$LOG/relay.log" 2>&1 &
pids+=($!)

echo -n "      waiting for relay :8443 "
for _ in $(seq 1 40); do
    if timeout 1 bash -c ">/dev/tcp/127.0.0.1/8443" 2>/dev/null; then echo OK; break; fi
    echo -n "."; sleep 0.5
done

echo "[2/4] adb reverse tcp:8443 (USB tunnel to the Quest)"
if command -v adb >/dev/null; then
    adb reverse tcp:8443 tcp:8443 || echo "      WARN: adb reverse failed — plug in/authorize the Quest, then rerun that command."
else
    echo "      WARN: adb not found on PATH."
fi

if [[ "${VIEW:-1}" == "1" ]]; then
    echo "[3/4] MuJoCo viewer windows (right + left)"
    "$VIEW_PY" "$VR_KIT/tools/viewer_client.py" --arm right --from-id molmoact-vr-eval >"$LOG/viewR.log" 2>&1 &
    pids+=($!)
    "$VIEW_PY" "$VR_KIT/tools/viewer_client.py" --arm left  --from-id molmoact-vr-eval >"$LOG/viewL.log" 2>&1 &
    pids+=($!)
else
    echo "[3/4] viewers disabled (VIEW=0)"
fi

echo "[4/4] launcher (sim, teleop-only) — Ctrl-C to stop everything"
echo "      Quest browser -> http://127.0.0.1:8443/ -> enter VR -> calibrate -> grip to move."
echo
# NOT exec: keep this shell alive so the EXIT trap cleans up the backgrounded
# relay/viewers when the launcher returns (Ctrl-C). exec would drop the trap
# and orphan them.
"$CLIENT_PY" "$ROOT/examples/yam/launch_yaml_eval_molmoact_vr.py" \
    --left_config_path  "$ROOT/examples/yam/configs/yam_left.yaml" \
    --right_config_path "$ROOT/examples/yam/configs/yam_right.yaml" \
    --ws-url ws://127.0.0.1:8443/ws \
    --sim --no-policy -n 1
