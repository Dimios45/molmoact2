#!/usr/bin/env bash
# Convert a finished eval session into a LeRobot v3.0 dataset.
#
#   examples/yam/run/convert_session.sh                    # labeled rollouts of the default session
#   INCLUDE_EVAL=1 examples/yam/run/convert_session.sh     # also the unlabeled ones in eval/
#   VCODEC=h264 examples/yam/run/convert_session.sh        # if ffmpeg lacks libsvtav1
#   SESSION=yam_eval_runs/data/session examples/yam/run/convert_session.sh
#
# Any extra arguments are passed through to convert_rollouts.py, so e.g.
#   examples/yam/run/convert_session.sh --dry-run
# lists what would be converted without writing anything.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
VENV="$ROOT/examples/yam/.venv-lerobot"
SESSION="${SESSION:-$ROOT/yam_eval_runs/data/session}"

if [[ ! -x "$VENV/bin/python" ]]; then
    echo "The LeRobot conversion venv does not exist yet. Build it once —"
    echo "the commands are in the LeRobot setup section of examples/yam/README.md."
    echo
    echo "(It is separate from the client venv because lerobot needs Python >=3.12"
    echo " and the client venv is pinned to 3.11 for pyrealsense2 and i2rt.)"
    exit 1
fi

args=(--session-dir "$SESSION")
[[ "${INCLUDE_EVAL:-0}" == "1" ]] && args+=(--include-eval)
[[ -n "${VCODEC:-}" ]] && args+=(--vcodec "$VCODEC")
[[ -n "${OUTPUT_DIR:-}" ]] && args+=(--output-dir "$OUTPUT_DIR")

exec "$VENV/bin/python" "$ROOT/examples/yam/convert_rollouts.py" "${args[@]}" "$@"
