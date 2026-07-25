#!/usr/bin/env bash
# Tear down the MolmoAct2 VR stack started by start_nuc.sh.
#
# Sends Ctrl-C to the eval window first so the launcher's atexit hook parks
# the arms at their start position and flushes any in-progress rollout, then
# kills the whole tmux session (camera server + relay included).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=nuc.env
source "$SCRIPT_DIR/nuc.env"
S="${TMUX_SESSION:-molmoact-vr}"

if ! tmux has-session -t "$S" 2>/dev/null; then
    echo "no tmux session '$S' running — nothing to stop."
    exit 0
fi

if tmux list-windows -t "$S" -F '#{window_name}' 2>/dev/null | grep -qx eval; then
    echo "Ctrl-C to eval launcher (parks arms, flushes rollout)..."
    tmux send-keys -t "$S:eval" C-c
    sleep 4   # give _park_robot() time to interpolate the arms home
fi

echo "killing tmux session '$S'..."
tmux kill-session -t "$S"
echo "done."
