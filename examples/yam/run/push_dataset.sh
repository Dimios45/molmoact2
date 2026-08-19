#!/usr/bin/env bash
# Push a converted LeRobot v3.0 dataset to the Hugging Face Hub.
#
# Runs in the same venv as the conversion (examples/yam/.venv-lerobot), since
# lerobot already depends on huggingface_hub — convert then push, one place.
#
# push_dataset.py itself imports no lerobot, so it also works from the client
# venv; that is the fallback below, for pushing a dataset that was converted
# elsewhere. It is not a step you normally choose between.
#
#   REPO_ID=me/yam-eval examples/yam/run/push_dataset.sh                 # newest dataset
#   REPO_ID=me/yam-eval examples/yam/run/push_dataset.sh --dry-run       # check first
#   REPO_ID=me/yam-eval DATASET=path/to/dataset examples/yam/run/push_dataset.sh
#   REPO_ID=me/yam-eval PUBLIC=1 examples/yam/run/push_dataset.sh        # public repo
#
# Authenticate once:  examples/yam/.venv-lerobot/bin/hf auth login
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SESSION="${SESSION:-$ROOT/yam_eval_runs/data/session}"

# Whichever interpreter has huggingface_hub, conversion venv first.
PY=""
for candidate in "$ROOT/examples/yam/.venv-lerobot/bin/python" \
                 "$ROOT/examples/yam/.venv/bin/python"; do
    [[ -x "$candidate" ]] || continue
    if "$candidate" -c "import huggingface_hub" 2>/dev/null; then PY="$candidate"; break; fi
done
if [[ -z "$PY" ]]; then
    echo "No venv here has huggingface_hub. Build the conversion venv — the"
    echo "commands are in the LeRobot setup section of examples/yam/README.md."
    exit 1
fi

if [[ -z "${REPO_ID:-}" ]]; then
    echo "REPO_ID is required, e.g.:"
    echo "    REPO_ID=your-user/yam-eval examples/yam/run/push_dataset.sh"
    exit 1
fi

# Newest converted dataset unless one was named. Sorted by name, which is a
# timestamp, so the last is the most recent.
if [[ -z "${DATASET:-}" ]]; then
    # <ts>/meta/info.json is three levels below eval_lerobot_v30.
    DATASET="$(find "$SESSION/eval_lerobot_v30" -mindepth 3 -maxdepth 3 \
        -name info.json -path '*/meta/*' 2>/dev/null | sort | tail -1)"
    DATASET="${DATASET%/meta/info.json}"
    if [[ -z "$DATASET" ]]; then
        echo "No converted dataset found under $SESSION/eval_lerobot_v30."
        echo "Convert a session first:  examples/yam/run/convert_session.sh"
        exit 1
    fi
    echo "Using newest dataset: $DATASET"
fi

args=("$DATASET" --repo-id "$REPO_ID")
[[ "${PUBLIC:-0}" == "1" ]] && args+=(--public)

exec "$PY" "$ROOT/examples/yam/push_dataset.py" "${args[@]}" "$@"
