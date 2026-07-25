#!/usr/bin/env bash
# Run this ON THE 4090 GPU BOX (not the NUC).
#
# Serves the allenai/MolmoAct2-BimanualYAM checkpoint over HTTP on :8202,
# bound to 0.0.0.0 so the YAM NUC can POST observations across the LAN.
#
# Uses whatever Python env is active (this box runs the `molmoact2-policy-server`
# conda env). Set RUNNER="uv run" to use the repo's uv .venv instead.
#
#   conda activate molmoact2-policy-server && examples/yam/run/start_server.sh
#   PORT=8202 DTYPE=bfloat16 examples/yam/run/start_server.sh
#   RUNNER="uv run" examples/yam/run/start_server.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PORT="${PORT:-8202}"
DTYPE="${DTYPE:-bfloat16}"
RUNNER="${RUNNER:-}"          # e.g. "uv run"; empty => use the active env's python

cd "$ROOT"
echo "Starting MolmoAct2-BimanualYAM server on 0.0.0.0:$PORT (dtype=$DTYPE)"
echo "Point the NUC's MOLMOACT_SERVER at this box, e.g. 192.168.0.136:$PORT"
exec $RUNNER python examples/yam/host_server_yam.py \
    --host 0.0.0.0 --port "$PORT" --dtype "$DTYPE" "$@"
