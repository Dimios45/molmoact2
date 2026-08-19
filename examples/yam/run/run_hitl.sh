#!/usr/bin/env bash
# CLIENT SCRIPT 2 of 2 — MolmoAct2 inference with Meta Quest human in the loop.
#
# One terminal: starts the 3-camera server and the vr-teleop relay in the
# background, wires the USB tunnel to the Quest, then runs the policy loop in
# the foreground.
#
# In VR:  right-B pauses the policy (arm holds position)
#         hold grip  -> teleoperate that arm and correct it
#         right-B    -> resume the policy from wherever the arm ended up
#         y / n / q in the cv2 window ends the episode (success/failure/quit)
#
# After the relay starts you MUST open the Quest browser at
# http://127.0.0.1:8443/ and click "Start Teleop", or the controllers stream
# nothing and the buttons do nothing.
#
#   examples/yam/run/run_hitl.sh                       # 1 episode, no time limit
#   EPISODES=5 EPISODE_TIME=120 examples/yam/run/run_hitl.sh
#   TRANSPORT=raw examples/yam/run/run_hitl.sh
#   SIM=1 examples/yam/run/run_hitl.sh                 # MuJoCo sim, no hardware
#   VIEW=0 SIM=1 ...                                   # sim without MuJoCo viewer windows
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
VR_KIT="${VR_KIT:-$ROOT/third_party/vr-teleop-kit}"   # vendored in-tree
export YAM_XML="${YAM_XML:-/home/yambox/i2rt/i2rt/robot_models/arm/yam/yam.xml}"
# shellcheck source=nuc.env
source "$SCRIPT_DIR/nuc.env"

CLIENT_PY="$ROOT/examples/yam/.venv/bin/python"
RELAY_BIN="$VR_KIT/.venv/bin/vr-teleop-relay"
VIEW_PY="$VR_KIT/.venv/bin/python"
LEFT_CFG="$ROOT/examples/yam/configs/yam_left.yaml"
RIGHT_CFG="$ROOT/examples/yam/configs/yam_right.yaml"
# Helper logs go beside the rollouts, not in /tmp: a session that ends in a
# forced power-off is exactly the one whose logs you want, and a reboot clears
# /tmp. One timestamped directory per run, next to the episode data.
LOG="$ROOT/yam_eval_runs/data/session/logs/run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG"

EPISODES="${EPISODES:-1}"
EPISODE_TIME="${EPISODE_TIME:-0}"   # counts autonomous policy time only
TRANSPORT="${TRANSPORT:-jpeg}"
JPEG_QUALITY="${JPEG_QUALITY:-95}"
SIM_FLAG=""; [[ "${SIM:-0}" == "1" ]] && SIM_FLAG="--sim"

[[ -x "$CLIENT_PY" ]] || { echo "client venv missing: $CLIENT_PY (run setup_client_env.sh)"; exit 1; }
[[ -x "$RELAY_BIN" ]] || { echo "relay missing: $RELAY_BIN"; exit 1; }
[[ -f "$YAM_XML"   ]] || { echo "YAM_XML not found: $YAM_XML"; exit 1; }

pids=()
_cleaned=0
cleanup() {
    # Guarded: the trap fires for both INT and EXIT, which otherwise ran twice.
    [[ "$_cleaned" == "1" ]] && return; _cleaned=1
    echo; echo "shutting down helpers..."
    # SIGINT first so the camera server unwinds its ZMQ sockets and RealSense
    # pipelines; a bare SIGTERM mid-ZMQ-call makes it abort with a core dump.
    for p in "${pids[@]:-}"; do kill -INT "$p" 2>/dev/null || true; done
    for _ in 1 2 3 4 5 6; do
        pending=0
        for p in "${pids[@]:-}"; do kill -0 "$p" 2>/dev/null && pending=1; done
        [[ "$pending" == "0" ]] && return
        sleep 0.5
    done
    for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

wait_port() { local h=$1 p=$2 t=${3:-40} i=0; echo -n "  waiting $h:$p "; while (( i < t*2 )); do timeout 1 bash -c ">/dev/tcp/$h/$p" 2>/dev/null && { echo OK; return 0; }; echo -n .; sleep 0.5; ((i++)); done; echo TIMEOUT; return 1; }

echo "MolmoAct2 server : $MOLMOACT_SERVER"
echo "Helper logs      : $LOG"
srv="${MOLMOACT_SERVER#*://}"; srv="${srv%%/*}"
wait_port "${srv%%:*}" "${srv##*:}" 5 || echo "  WARN: server not reachable — start it on the GPU box first."

echo "[1/4] camera server (background)"
"$CLIENT_PY" "$ROOT/examples/yam/camera_server.py" --config "$LEFT_CFG" >"$LOG/cams.log" 2>&1 &
pids+=($!)
wait_port 127.0.0.1 5555 40 || { echo "camera server failed — see $LOG/cams.log"; exit 1; }

echo "[2/4] vr-teleop relay (background)"
"$RELAY_BIN" >"$LOG/relay.log" 2>&1 &
pids+=($!)
wait_port 127.0.0.1 8443 30 || { echo "relay failed — see $LOG/relay.log"; exit 1; }

echo "[3/4] adb reverse + optional MuJoCo viewers"
if command -v adb >/dev/null; then
    adb reverse tcp:8443 tcp:8443 2>/dev/null && echo "  adb reverse OK" \
        || echo "  WARN: adb reverse failed — plug in/authorize the Quest, then rerun that command."
else
    echo "  WARN: adb not found on PATH."
fi
if [[ "${SIM:-0}" == "1" && "${VIEW:-1}" == "1" ]]; then
    "$VIEW_PY" "$VR_KIT/tools/viewer_client.py" --arm right --from-id molmoact-vr-eval >"$LOG/viewR.log" 2>&1 & pids+=($!)
    "$VIEW_PY" "$VR_KIT/tools/viewer_client.py" --arm left  --from-id molmoact-vr-eval >"$LOG/viewL.log" 2>&1 & pids+=($!)
    echo "  MuJoCo viewer windows started (sim)"
fi

echo "[4/4] HITL loop — episodes=$EPISODES, per-episode=${EPISODE_TIME}s policy time, transport=$TRANSPORT"
echo "      Quest: open http://127.0.0.1:8443/ and click 'Start Teleop' NOW."
echo "      right-B pause | hold grip to correct | right-B resume"
echo
# Not exec: keep this shell so the EXIT trap tears the helpers down.
"$CLIENT_PY" "$ROOT/examples/yam/launch_yaml_eval_molmoact_vr.py" \
    --left_config_path "$LEFT_CFG" --right_config_path "$RIGHT_CFG" \
    --ws-url ws://127.0.0.1:8443/ws \
    --num-episodes "$EPISODES" \
    --episode-time-s "$EPISODE_TIME" \
    --transport "$TRANSPORT" \
    --jpeg-quality "$JPEG_QUALITY" \
    $SIM_FLAG "$@"
