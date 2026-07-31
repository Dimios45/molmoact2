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
# CUDA graphs make the action expert ~cuda-graph fast: measured ~0.5s/inference
# with real 360x640 cams vs 9-16s without. On by default; CUDA_GRAPH=0 disables.
CUDA_GRAPH="${CUDA_GRAPH:-1}"
GRAPH_FLAG=""; [[ "$CUDA_GRAPH" == "1" ]] && GRAPH_FLAG="--cuda-graph"

cd "$ROOT"

# Refuse to start a second instance. Two servers each load ~21 GB of weights,
# which exceeds a 24 GB 4090 and fails as a confusing "CUDA out of memory"
# during CUDA-graph capture, plus "address already in use" on the port.
if existing=$(pgrep -af "host_server_yam.py" | grep -v "^$$ "); then
    echo "ERROR: host_server_yam.py is already running:" >&2
    echo "$existing" >&2
    echo "Stop it first:  pkill -f host_server_yam.py" >&2
    exit 1
fi
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
    echo "ERROR: port $PORT is already in use (stale server?). Free it first." >&2
    exit 1
fi
if command -v nvidia-smi >/dev/null; then
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [[ "${used:-0}" -gt 2000 ]] && echo "WARNING: ${used} MiB VRAM already in use — cuda-graph capture may OOM."
fi

echo "Starting MolmoAct2-BimanualYAM server on 0.0.0.0:$PORT (dtype=$DTYPE, cuda_graph=$CUDA_GRAPH)"
echo "Point the NUC's MOLMOACT_SERVER at this box, e.g. 192.168.0.172:$PORT"
exec $RUNNER python examples/yam/host_server_yam.py \
    --host 0.0.0.0 --port "$PORT" --dtype "$DTYPE" $GRAPH_FLAG "$@"
