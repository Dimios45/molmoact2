#!/usr/bin/env bash
# CLIENT SCRIPT 1 of 2 — autonomous MolmoAct2 inference, no human in the loop.
#
# One terminal: starts the 3-camera server in the background, then runs the
# policy loop in the foreground with a live 3-pane camera window. You type the
# task instruction per episode; Ctrl-C ends that episode and returns you to the
# prompt for the next one; typing `q` at the prompt ends the session.
# Action chunks are prefetched, so the arm does not stall between chunks.
#
# The MolmoAct2 server must already be running on the GPU box (see
# examples/yam/run/start_server.sh) at $MOLMOACT_SERVER from nuc.env.
#
#   examples/yam/run/run_inference.sh                      # 1 episode, no time limit
#   EPISODES=5 EPISODE_TIME=60 examples/yam/run/run_inference.sh
#   TRANSPORT=raw examples/yam/run/run_inference.sh        # raw frames instead of JPEG q95
#   SIM=1 examples/yam/run/run_inference.sh                # MuJoCo sim, no hardware
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
# shellcheck source=nuc.env
source "$SCRIPT_DIR/nuc.env"

CLIENT_PY="$ROOT/examples/yam/.venv/bin/python"
LEFT_CFG="$ROOT/examples/yam/configs/yam_left.yaml"
RIGHT_CFG="$ROOT/examples/yam/configs/yam_right.yaml"
# Helper logs go beside the rollouts, not in /tmp: a session that ends in a
# forced power-off is exactly the one whose logs you want, and a reboot clears
# /tmp. One timestamped directory per run, next to the episode data.
LOG="$ROOT/yam_eval_runs/data/session/logs/run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG"

EPISODES="${EPISODES:-1}"          # number of episodes
EPISODE_TIME="${EPISODE_TIME:-0}"  # per-episode seconds; 0 = until Ctrl-C
TRANSPORT="${TRANSPORT:-jpeg}"     # jpeg | raw
JPEG_QUALITY="${JPEG_QUALITY:-95}"
SIM_FLAG=""; [[ "${SIM:-0}" == "1" ]] && SIM_FLAG="--sim"

[[ -x "$CLIENT_PY" ]] || { echo "client venv missing: $CLIENT_PY (run setup_client_env.sh)"; exit 1; }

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

echo "[1/2] camera server (background, log: $LOG/cams.log)"
"$CLIENT_PY" "$ROOT/examples/yam/camera_server.py" --config "$LEFT_CFG" >"$LOG/cams.log" 2>&1 &
pids+=($!)
wait_port 127.0.0.1 5555 40 || { echo "camera server failed — see $LOG/cams.log"; exit 1; }

echo "[2/2] inference loop — episodes=$EPISODES, per-episode=${EPISODE_TIME}s, transport=$TRANSPORT"
echo
# Not exec: keep this shell so the EXIT trap stops the camera server.
"$CLIENT_PY" "$ROOT/examples/yam/launch_molmoact_inference.py" \
    --left_config_path "$LEFT_CFG" --right_config_path "$RIGHT_CFG" \
    --num-episodes "$EPISODES" \
    --episode-time-s "$EPISODE_TIME" \
    --transport "$TRANSPORT" \
    --jpeg-quality "$JPEG_QUALITY" \
    $SIM_FLAG "$@"
