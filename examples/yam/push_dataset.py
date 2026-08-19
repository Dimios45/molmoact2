#!/usr/bin/env python3
"""Push a local LeRobot v3.0 dataset to the Hugging Face Hub.

Normally run via `examples/yam/run/push_dataset.sh`, in the same venv as the
conversion (`examples/yam/.venv-lerobot`) — `lerobot` already depends on
`huggingface_hub`, so nothing extra is needed there.

This module imports no `lerobot` of its own, which is deliberate: uploading is a
`huggingface_hub` operation on a directory that is already on disk, so it also
runs in the client venv when a dataset was converted on another machine.

    PY=examples/yam/.venv-lerobot/bin/python

    # What would be uploaded, and how much
    $PY examples/yam/push_dataset.py <dataset-dir> --repo-id me/yam-eval --dry-run

    # Push it (private by default)
    $PY examples/yam/push_dataset.py <dataset-dir> --repo-id me/yam-eval

    # Public instead
    $PY examples/yam/push_dataset.py <dataset-dir> --repo-id me/yam-eval --public

Authenticate once first: `hf auth login` (or set `HF_TOKEN`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

# Files that carry no information for a consumer of the dataset and only slow
# the upload down.
IGNORE_PATTERNS = ["*.pyc", "__pycache__/*", ".DS_Store", "*.tmp"]


def _dir_size(path: Path) -> Tuple[int, int]:
    """(bytes, file count) under ``path``."""
    total, count = 0, 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
            count += 1
    return total, count


def _human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} TB"


def validate_dataset(dataset_dir: Path) -> Optional[str]:
    """Return an error string if this is not a complete v3.0 dataset.

    Checked before uploading, not after: `finalize()` writes `meta/info.json`
    last, so its absence means the conversion did not finish, and a truncated
    dataset on the Hub is worse than no dataset — it looks valid until someone
    tries to train on it.
    """
    if not dataset_dir.is_dir():
        return f"not a directory: {dataset_dir}"

    info_path = dataset_dir / "meta" / "info.json"
    if not info_path.is_file():
        return (
            f"{info_path} is missing — this dataset was never finalized.\n"
            "  Re-run the conversion:  examples/yam/run/convert_session.sh"
        )
    try:
        info = json.loads(info_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return f"could not read {info_path}: {exc}"

    version = str(info.get("codebase_version", ""))
    if not version.startswith("v3"):
        return (
            f"codebase_version is {version!r}, expected v3.x. This uploader is "
            "for v3.0 datasets; a v2.1 dataset needs converting first."
        )
    if not int(info.get("total_episodes", 0)):
        return "meta/info.json reports 0 episodes — nothing to publish."
    return None


def push(
    dataset_dir: Path,
    repo_id: str,
    private: bool = True,
    tag_v30: bool = True,
    commit_message: Optional[str] = None,
) -> int:
    """Upload ``dataset_dir`` to the ``repo_id`` dataset repo. Returns an exit code."""
    try:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError
    except ImportError:
        print("ERROR: huggingface_hub is not installed in this interpreter.")
        print("  Use run/push_dataset.sh, which picks a venv that has it.")
        return 2

    api = HfApi()
    try:
        who = api.whoami()
    except Exception as exc:  # noqa: BLE001 — any auth failure means the same thing
        print(f"ERROR: not authenticated with Hugging Face ({exc}).")
        print("  Log in once:  hf auth login")
        print("  or export HF_TOKEN=<token>")
        return 2
    print(f"Authenticated as: {who.get('name', '?')}")

    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    size, files = _dir_size(dataset_dir)
    print(f"Dataset    : {dataset_dir}")
    print(f"  version  : {info.get('codebase_version')}")
    print(f"  episodes : {info.get('total_episodes')}  frames: {info.get('total_frames')}")
    print(f"  upload   : {files} files, {_human(size)}")
    print(f"Target     : {repo_id}  ({'private' if private else 'PUBLIC'})")

    try:
        url = api.create_repo(
            repo_id, repo_type="dataset", private=private, exist_ok=True
        )
        print(f"Repo       : {url}")

        # create_repo(exist_ok=True) returns early for a repo that already
        # exists and does NOT apply `private`, so re-pushing with a different
        # visibility would silently keep the old one. Set it explicitly.
        try:
            repo_meta = api.repo_info(repo_id, repo_type="dataset")
            if bool(getattr(repo_meta, "private", private)) != private:
                api.update_repo_settings(
                    repo_id, repo_type="dataset", private=private
                )
                print(f"Visibility : changed to {'private' if private else 'PUBLIC'}")
        except HfHubHTTPError as exc:
            # Not fatal: the data still uploads, but say so rather than let the
            # caller believe a visibility change took effect.
            print(f"WARNING: could not set visibility: {exc}")
        api.upload_folder(
            folder_path=str(dataset_dir),
            repo_id=repo_id,
            repo_type="dataset",
            ignore_patterns=IGNORE_PATTERNS,
            commit_message=commit_message or f"Add {info.get('total_episodes')} YAM eval episodes",
        )
    except HfHubHTTPError as exc:
        print(f"\nERROR: upload failed: {exc}")
        print("  The local dataset is untouched — retry the same command.")
        return 1

    if tag_v30:
        # lerobot resolves some dataset loads by revision, and the v3.0 tag is
        # what its loaders look for. exist_ok-style handling because re-pushing
        # an updated dataset must not fail on an already-present tag.
        try:
            existing = {t.name for t in api.list_repo_refs(repo_id, repo_type="dataset").tags}
            if "v3.0" in existing:
                print("Tag        : v3.0 already present")
            else:
                api.create_tag(repo_id, tag="v3.0", repo_type="dataset")
                print("Tag        : v3.0 created")
        except HfHubHTTPError as exc:
            # The data is up; a missing tag is a nuisance, not a failure.
            print(f"WARNING: could not create the v3.0 tag: {exc}")

    print(f"\nDone: https://huggingface.co/datasets/{repo_id}")
    print("Train from the Hub with:")
    print(f"    --dataset.repo_id={repo_id}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Push a local LeRobot v3.0 dataset to the Hugging Face Hub.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("dataset_dir", type=Path,
                    help="Local dataset directory (the one holding meta/info.json).")
    ap.add_argument("--repo-id", required=True, metavar="USER/NAME",
                    help="Hub dataset repo to push to.")
    ap.add_argument("--public", action="store_true",
                    help="Create the repo public. Default is private — eval "
                         "rollouts contain footage of your workspace.")
    ap.add_argument("--no-tag", action="store_true",
                    help="Skip creating the v3.0 tag.")
    ap.add_argument("-m", "--message", help="Commit message for the upload.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Validate and report size, then exit without uploading.")
    args = ap.parse_args()

    dataset_dir = args.dataset_dir.expanduser()
    problem = validate_dataset(dataset_dir)
    if problem:
        print(f"ERROR: {problem}")
        return 1

    if args.dry_run:
        info = json.loads((dataset_dir / "meta" / "info.json").read_text())
        size, files = _dir_size(dataset_dir)
        print(f"Dataset    : {dataset_dir}")
        print(f"  version  : {info.get('codebase_version')}")
        print(f"  episodes : {info.get('total_episodes')}  frames: {info.get('total_frames')}")
        print(f"  would upload {files} files, {_human(size)}")
        print(f"Target     : {args.repo_id}  ({'PUBLIC' if args.public else 'private'})")
        print("\n--dry-run: nothing uploaded.")
        return 0

    return push(
        dataset_dir=dataset_dir,
        repo_id=args.repo_id,
        private=not args.public,
        tag_v30=not args.no_tag,
        commit_message=args.message,
    )


if __name__ == "__main__":
    raise SystemExit(main())
