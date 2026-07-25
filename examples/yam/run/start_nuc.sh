#!/usr/bin/env bash
# One-command NUC-side bring-up for the MolmoAct2 VR human-in-the-loop stack.
#
# Starts three long-lived processes together in a tmux session:
#   0 cams   - molmoact2 camera server (owns the 3 RealSense cameras, serves
#              obs over ZMQ + a PUB stream the cv2 viewer subscribes to)
#   1 relay  - vr-teleop-relay (WebXR page + pose/haptics WebSocket for the Quest)
#   2 eval   - launch_yaml_eval_molmoact_vr.py (policy rollout + pause/teleop/resume)
#
# The cameras + relay come up first; once both are listening the eval launcher
# starts (it needs the ZMQ camera server built into its env and an open WS to
# the relay at connect() time). The 4090 GPU box must already be running
# host_server_yam.py at $MOLMOACT_SERVER.
#
# Usage:
#   examples/yam/run/start_nuc.sh          # attaches to the tmux session
#   examples/yam/run/start_nuc.sh -d       # start detached (headless)
set -euo pipefail

DETACH=0
[[ "${1:-}" == "-d" || "${1:-}" == "--detach" ]] && DETACH=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"                 # molmoact2 repo root
VR_KIT="${VR_KIT:-/home/yambox/vr-teleop-kit}"            # vr-teleop-kit checkout

# shellcheck source=nuc.env
source "$SCRIPT_DIR/nuc.env"

CLIENT_PY="$ROOT/examples/yam/.venv/bin/python"
RELAY_BIN="$VR_KIT/.venv/bin/vr-teleop-relay"
LEFT_CFG="$ROOT/examples/yam/configs/yam_left.yaml"
RIGHT_CFG="$ROOT/examples/yam/configs/yam_right.yaml"
CERT="$VR_KIT/certs/cert.pem"
KEY="$VR_KIT/certs/key.pem"

die() { echo "ERROR: $*" >&2; exit 1; }

# ---- preflight ---------------------------------------------------------
USE_TLS="${USE_TLS:-0}"
[[ -x "$CLIENT_PY" ]] || die "client venv missing: $CLIENT_PY (run: examples/yam/run/setup_client_env.sh)"
[[ -x "$RELAY_BIN" ]] || die "relay not installed: $RELAY_BIN (pip install -e \"$VR_KIT[relay]\" in its venv)"
[[ -f "$YAM_XML" ]] || die "YAM_XML not found: $YAM_XML"
[[ "$MOLMOACT_SERVER" == *".___"* || -z "$MOLMOACT_SERVER" ]] && \
    die "set MOLMOACT_SERVER (the 4090 box) in $SCRIPT_DIR/nuc.env"
if [[ "$USE_TLS" == "1" ]]; then
    [[ -f "$CERT" && -f "$KEY" ]] || die "USE_TLS=1 but cert/key missing under $VR_KIT/certs/"
fi

echo "molmoact2 root : $ROOT"
echo "vr-teleop-kit  : $VR_KIT"
echo "4090 server    : $MOLMOACT_SERVER"
echo "relay WS       : $WS_URL  (TLS=$USE_TLS)"
echo "rollouts       : $NUM_ROLLOUTS"

# adb reverse so the USB-tethered Quest reaches the relay on 127.0.0.1:8443
# (the proven low-latency transport). Non-fatal: if the headset isn't plugged
# in yet, run `adb reverse tcp:8443 tcp:8443` by hand once it is. Skipped for
# the Wi-Fi/TLS path.
if [[ "$USE_TLS" != "1" ]]; then
    if command -v adb >/dev/null; then
        if adb reverse tcp:8443 tcp:8443 2>/dev/null; then
            echo "adb reverse    : tcp:8443 -> Quest OK"
        else
            echo "WARNING: adb reverse failed — plug in/authorize the Quest, then: adb reverse tcp:8443 tcp:8443"
        fi
    else
        echo "WARNING: adb not found — install platform-tools, or use the Wi-Fi path (USE_TLS=1)."
    fi
fi

# Confirm the 4090 server is reachable (non-fatal warning — it may still be
# starting up). Strips scheme/path to a host:port for the TCP probe.
srv="${MOLMOACT_SERVER#http://}"; srv="${srv#https://}"; srv="${srv%%/*}"
shost="${srv%%:*}"; sport="${srv##*:}"; [[ "$sport" == "$shost" ]] && sport=8202
if timeout 2 bash -c ">/dev/tcp/$shost/$sport" 2>/dev/null; then
    echo "4090 server    : reachable at $shost:$sport"
else
    echo "WARNING: 4090 server not reachable at $shost:$sport yet — start host_server_yam.py there."
fi

# ---- tmux session ------------------------------------------------------
S="$TMUX_SESSION"
if tmux has-session -t "$S" 2>/dev/null; then
    die "tmux session '$S' already running — stop it first: examples/yam/run/stop_nuc.sh"
fi

# Pane 0: camera server (owns the RealSense; must be up before the eval env builds).
tmux new-session -d -s "$S" -n cams -c "$ROOT" \
    "$CLIENT_PY examples/yam/camera_server.py --config $LEFT_CFG; exec bash"

# Pane 1: vr-teleop relay (pose/haptics + WebXR page). It lazy-opens cameras
# only on a WebRTC request, so it won't fight the camera server unless the
# operator explicitly enables in-VR camera panels.
if [[ "$USE_TLS" == "1" ]]; then
    RELAY_CMD="$RELAY_BIN --host 0.0.0.0 --ssl-keyfile $KEY --ssl-certfile $CERT"
else
    RELAY_CMD="$RELAY_BIN"          # defaults: 127.0.0.1:8443, plain ws (for adb reverse)
fi
tmux new-window -t "$S" -n relay -c "$VR_KIT" "$RELAY_CMD; exec bash"

# ---- wait for cams + relay to be listening -----------------------------
wait_port() {  # host port label timeout_s
    local host="$1" port="$2" label="$3" t="${4:-30}" i=0
    echo -n "waiting for $label ($host:$port) "
    while (( i < t*2 )); do
        if timeout 1 bash -c ">/dev/tcp/$host/$port" 2>/dev/null; then echo "OK"; return 0; fi
        echo -n "."; sleep 0.5; ((i++))
    done
    echo " TIMEOUT"; return 1
}
wait_port 127.0.0.1 5555 "camera server" 40 || die "camera server never came up — check: tmux attach -t $S (window 'cams')"
wait_port 127.0.0.1 8443 "vr-teleop relay" 30 || die "relay never came up — check: tmux attach -t $S (window 'relay')"

# Pane 2: the VR eval launcher. Env (MOLMOACT_SERVER / YAM_XML / rest poses)
# is inherited from this shell, which sourced nuc.env above.
tmux new-window -t "$S" -n eval -c "$ROOT" \
    "$CLIENT_PY examples/yam/launch_yaml_eval_molmoact_vr.py \
        --left_config_path $LEFT_CFG \
        --right_config_path $RIGHT_CFG \
        --ws-url $WS_URL \
        -n $NUM_ROLLOUTS; exec bash"

echo
echo "Stack up in tmux session '$S':  cams | relay | eval"
if [[ "$USE_TLS" == "1" ]]; then
    echo "  Quest headset -> https://192.168.0.180:8443/  (accept the cert warning, enter VR)"
else
    echo "  Quest headset (USB) -> http://127.0.0.1:8443/  (via adb reverse; enter VR)"
fi
echo "  Stop everything:  examples/yam/run/stop_nuc.sh"

if (( DETACH )); then
    echo "(started detached — attach with: tmux attach -t $S)"
else
    tmux select-window -t "$S:eval"
    tmux attach -t "$S"
fi
