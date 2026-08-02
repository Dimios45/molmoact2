#!/usr/bin/env bash
# STAGE 2 — full sim in ONE terminal: the MolmoAct policy drives the SIM arm,
# and you pause/correct/resume with the Quest. Still --sim, so NO hardware.
#
# Needs the 4090 server (host_server_yam.py) running at $MOLMOACT_SERVER and
# the 3 RealSense cameras (real images feed the policy; the arm is still sim).
# Ctrl-C the launcher and everything else is cleaned up.
#
#   examples/yam/run/sim_full.sh            # with viewer + cv2 windows
#   VIEW=0 examples/yam/run/sim_full.sh     # no MuJoCo viewer windows
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
VR_KIT="${VR_KIT:-$ROOT/third_party/vr-teleop-kit}"   # vendored in-tree
export YAM_XML="${YAM_XML:-/home/yambox/i2rt/i2rt/robot_models/arm/yam/yam.xml}"
# shellcheck source=nuc.env
source "$SCRIPT_DIR/nuc.env"   # MOLMOACT_SERVER (the 4090 box), etc.

CLIENT_PY="$ROOT/examples/yam/.venv/bin/python"
RELAY_BIN="$VR_KIT/.venv/bin/vr-teleop-relay"
VIEW_PY="$VR_KIT/.venv/bin/python"
LEFT_CFG="$ROOT/examples/yam/configs/yam_left.yaml"
RIGHT_CFG="$ROOT/examples/yam/configs/yam_right.yaml"
LOG=/tmp/molmoact-sim; mkdir -p "$LOG"

pids=()
cleanup() { echo; echo "shutting down helpers..."; for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM

wait_port() { local h=$1 p=$2 t=${3:-40} i=0; echo -n "  waiting $h:$p "; while (( i < t*2 )); do timeout 1 bash -c ">/dev/tcp/$h/$p" 2>/dev/null && { echo OK; return 0; }; echo -n .; sleep 0.5; ((i++)); done; echo TIMEOUT; return 1; }

echo "4090 server: $MOLMOACT_SERVER"
srv="${MOLMOACT_SERVER#*://}"; srv="${srv%%/*}"; wait_port "${srv%%:*}" "${srv##*:}" 5 || \
    echo "  WARN: 4090 server not reachable — start host_server_yam.py there first."

echo "[1/4] camera server (background)"
"$CLIENT_PY" "$ROOT/examples/yam/camera_server.py" --config "$LEFT_CFG" >"$LOG/cams.log" 2>&1 &
pids+=($!); wait_port 127.0.0.1 5555 40 || { echo "camera server failed — see $LOG/cams.log"; exit 1; }

echo "[2/4] relay (background)"
"$RELAY_BIN" >"$LOG/relay.log" 2>&1 &
pids+=($!); wait_port 127.0.0.1 8443 30 || { echo "relay failed — see $LOG/relay.log"; exit 1; }

echo "[3/4] adb reverse + viewers"
command -v adb >/dev/null && (adb reverse tcp:8443 tcp:8443 || echo "  WARN adb reverse failed")
if [[ "${VIEW:-1}" == "1" ]]; then
    "$VIEW_PY" "$VR_KIT/tools/viewer_client.py" --arm right --from-id molmoact-vr-eval >"$LOG/viewR.log" 2>&1 & pids+=($!)
    "$VIEW_PY" "$VR_KIT/tools/viewer_client.py" --arm left  --from-id molmoact-vr-eval >"$LOG/viewL.log" 2>&1 & pids+=($!)
fi

echo "[4/4] launcher (SIM + policy) — right-B pause / grip correct / right-B resume. Ctrl-C to stop."
echo
# NOT exec: keep this shell so the EXIT trap tears down the backgrounded
# camera server / relay / viewers when the launcher returns (Ctrl-C).
"$CLIENT_PY" "$ROOT/examples/yam/launch_yaml_eval_molmoact_vr.py" \
    --left_config_path "$LEFT_CFG" --right_config_path "$RIGHT_CFG" \
    --ws-url ws://127.0.0.1:8443/ws --sim -n 1
