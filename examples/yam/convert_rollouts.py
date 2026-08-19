#!/usr/bin/env python3
"""Convert saved YAM eval rollouts into a LeRobot v3.0 dataset.

Runs in the LeRobot venv (`examples/yam/.venv-lerobot`, Python 3.12), NOT the
client venv: lerobot requires Python >= 3.12 while the client venv is pinned to
3.11 for pyrealsense2 and i2rt. That is why conversion is a separate process
rather than an import inside the launchers.

    # Everything labeled in the default session dir
    examples/yam/run/convert_session.sh

    # Or directly
    examples/yam/.venv-lerobot/bin/python examples/yam/convert_rollouts.py \\
        --session-dir yam_eval_runs/data/session

    # Specific rollouts, including unlabeled ones left in eval/
    examples/yam/.venv-lerobot/bin/python examples/yam/convert_rollouts.py \\
        --rollout yam_eval_runs/data/session/success/2026-08-03/20260803_001949 \\
        --rollout yam_eval_runs/data/session/eval/20260803_002211

The output is a complete v3.0 dataset -- `meta/info.json` with
`codebase_version: "v3.0"`, parquet data shards, mp4 video shards -- written by
`create_lerobot_dataset_v30`, whose mandatory `finalize()` call is what makes
the result loadable. Point training straight at the output directory:

    --dataset.repo_id=/abs/path/to/eval_lerobot_v30/<timestamp>
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _load_config_defaults(config_path: Path) -> Dict[str, Any]:
    """Conversion knobs from a launcher config's ``lerobot:`` block.

    Reading them here means a converted-after-the-fact session gets the same
    fps, codec and action mode as one converted inline at the end of a run.
    """
    try:
        from omegaconf import OmegaConf
    except ImportError:
        return {}
    if not config_path.is_file():
        return {}
    cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=False)
    lr = (cfg.get("lerobot") or {}) if isinstance(cfg, dict) else {}
    storage = (cfg.get("storage") or {}) if isinstance(cfg, dict) else {}
    return {
        "fps": int(lr.get("fps", cfg.get("hz", 30))),
        "robot_type": str(lr.get("robot_type", "molmoact_dual_arm")),
        "repo_id": str(lr.get("hf_repo_id", "local/yam_eval_session")),
        "action_mode": str(lr.get("action_mode", "next_joint_fields")),
        "vcodec": str(lr.get("vcodec", "libsvtav1")),
        "sanitize": bool(lr.get("sanitize_online_viz_meta", True)),
        "writer_processes": int(lr.get("image_writer_processes", 0)),
        "writer_threads": int(lr.get("image_writer_threads", 0)),
        "parallel_encoding": bool(lr.get("parallel_encoding", True)),
        "base_dir": str(storage.get("base_dir", "./yam_eval_runs")),
        "task_directory": str(storage.get("task_directory", "session")),
    }


def _human_steps(rollout_dir: Path) -> int:
    """How many steps of this rollout a human drove, from the h5 ``source`` tag.

    Returns 0 for autonomous rollouts and for ones recorded before the tag
    existed, so an old dataset still converts rather than erroring.
    """
    try:
        import h5py

        with h5py.File(rollout_dir / "episode.h5", "r") as f:
            if "source" not in f:
                return 0
            return sum(
                1 for x in f["source"][:]
                if (x.decode() if isinstance(x, bytes) else str(x)) == "human"
            )
    except Exception:  # noqa: BLE001 — a summary must never block a conversion
        return 0


def _collect(session_dir: Path, include_eval: bool) -> List[Path]:
    """Labeled rollouts under a session dir, oldest first.

    ``success/`` and ``failure/`` nest by date; ``eval/`` holds rollouts that
    were never labeled (timeout, quit, or a crash) and is skipped unless asked
    for, since an aborted rollout is usually not something you want in a
    training set.
    """
    out: List[Path] = []
    for label in ["success", "failure"] + (["eval"] if include_eval else []):
        label_dir = session_dir / label
        if label_dir.is_dir():
            out.extend(sorted(p.parent for p in label_dir.rglob("episode.h5")))
    return out


def main() -> int:
    boot = argparse.ArgumentParser(add_help=False)
    boot.add_argument(
        "--config", type=Path,
        default=Path(__file__).resolve().parent / "configs" / "yam_left.yaml",
        help="Launcher config to take conversion defaults from.",
    )
    boot_args, _ = boot.parse_known_args()
    d = _load_config_defaults(boot_args.config)

    ap = argparse.ArgumentParser(
        parents=[boot],
        description="Convert YAM eval rollouts to a LeRobot v3.0 dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--session-dir", type=Path,
                    default=Path(d.get("base_dir", "./yam_eval_runs")) / "data"
                    / d.get("task_directory", "session"),
                    help="Session directory to scan (default: %(default)s).")
    ap.add_argument("--rollout", type=Path, action="append", default=[],
                    metavar="DIR",
                    help="Convert this rollout specifically. Repeatable; "
                         "overrides --session-dir.")
    ap.add_argument("--output-dir", type=Path,
                    help="Where to write the dataset (default: "
                         "<session-dir>/eval_lerobot_v30/<timestamp>).")
    ap.add_argument("--include-eval", action="store_true",
                    help="Also convert unlabeled rollouts still in eval/.")
    ap.add_argument("--human-only", action="store_true",
                    help="Convert only rollouts that contain human (VR teleop) "
                         "corrections. This is an EPISODE-level filter: every "
                         "frame of a kept episode is written, because the mp4 "
                         "shards need contiguous frames. Filter individual "
                         "steps at training time on the 'source' column "
                         "(0=policy, 1=human), which is always carried.")
    ap.add_argument("--fps", type=int, default=d.get("fps", 30))
    ap.add_argument("--robot-type", default=d.get("robot_type", "molmoact_dual_arm"))
    ap.add_argument("--repo-id", default=d.get("repo_id", "local/yam_eval_session"),
                    help="repo_id stamped into meta/info.json. Nothing is "
                         "uploaded; this is just the dataset's name.")
    ap.add_argument("--action-mode", default=d.get("action_mode", "next_joint_fields"),
                    choices=["next_joint_fields", "next_state", "copy_state"])
    ap.add_argument("--vcodec", default=d.get("vcodec", "libsvtav1"),
                    choices=["h264", "hevc", "libsvtav1"],
                    help="h264 is faster and more widely available; "
                         "libsvtav1 is smaller but needs an ffmpeg built with it.")
    ap.add_argument("--push-to-hub", metavar="USER/NAME",
                    help="After converting, upload the dataset to this Hub "
                         "dataset repo (private unless --public). Uploading "
                         "needs only huggingface_hub, so it also works as a "
                         "separate step: examples/yam/run/push_dataset.sh")
    ap.add_argument("--public", action="store_true",
                    help="With --push-to-hub, create the repo public instead of private.")
    ap.add_argument("--dry-run", action="store_true",
                    help="List what would be converted and exit.")
    args = ap.parse_args()

    rollouts = [Path(r) for r in args.rollout] or _collect(
        args.session_dir, args.include_eval
    )
    rollouts = [r for r in rollouts if (r / "episode.h5").is_file()]

    # Report the policy/human split, and optionally keep only corrected episodes.
    kept, split = [], {}
    for r in rollouts:
        n_human = _human_steps(r)
        split[r] = n_human
        if not args.human_only or n_human > 0:
            kept.append(r)
    if args.human_only and len(kept) < len(rollouts):
        print(f"--human-only: {len(rollouts) - len(kept)} rollout(s) had no "
              "human corrections and were skipped.")
    rollouts = kept
    if not rollouts:
        where = args.session_dir if not args.rollout else "the given --rollout paths"
        print(f"No rollouts with an episode.h5 found in {where}.")
        if not args.include_eval and not args.rollout:
            print("Unlabeled rollouts live in eval/ — add --include-eval to take those too.")
        return 1

    output_dir = args.output_dir or (
        args.session_dir / "eval_lerobot_v30" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    print(f"Rollouts   : {len(rollouts)}")
    total_h = 0
    for r in rollouts:
        n = len(list((r / "front_rgb").glob("*.png"))) if (r / "front_rgb").is_dir() else 0
        h = split.get(r, 0)
        total_h += h
        tag = f"  [{h} human / {n} steps = {h / n * 100:.0f}% corrected]" if n and h else ""
        print(f"  {r}  ({n} frames){tag}")
    if total_h:
        print(f"Corrections: {total_h} human-driven steps carried in the "
              "'source' column (0=policy, 1=human)")
    print(f"Output     : {output_dir}")
    print(f"Settings   : fps={args.fps} vcodec={args.vcodec} "
          f"action_mode={args.action_mode} robot_type={args.robot_type}")
    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return 0

    try:
        from lerobot_convert import create_lerobot_dataset_v30, load_droid_layout_data
    except ImportError as exc:
        print(f"\nERROR: {exc}")
        print("lerobot is not importable in this interpreter. Build the "
              "conversion venv first — the commands are in the LeRobot setup "
              "section of examples/yam/README.md — then rerun with "
              "examples/yam/.venv-lerobot/bin/python.")
        return 2

    episodes = load_droid_layout_data(base_dir=None, explicit_paths=rollouts)
    if not episodes:
        print("\nERROR: no usable episodes — every rollout failed to load.")
        return 1

    if output_dir.exists() and any(output_dir.iterdir()):
        # Never merge into an existing dataset directory: the v3.0 writer does
        # not support resume, and a half-written dataset is worse than two.
        output_dir = output_dir.parent / f"{output_dir.name}_{datetime.now():%H%M%S}"
        print(f"\nOutput dir was non-empty; writing to {output_dir} instead.")

    print(f"\nConverting {len(episodes)} episodes...")
    create_lerobot_dataset_v30(
        episodes=episodes,
        output_dir=str(output_dir),
        repo_id=args.repo_id,
        fps=args.fps,
        robot_type=args.robot_type,
        action_mode=args.action_mode,
        sanitize_online_viz_meta=d.get("sanitize", True),
        vcodec=args.vcodec,
        image_writer_processes=d.get("writer_processes", 0),
        image_writer_threads=d.get("writer_threads", 0),
        parallel_encoding=d.get("parallel_encoding", True),
    )

    info = output_dir / "meta" / "info.json"
    print(f"\nWrote {output_dir}")
    if info.is_file():
        import json

        meta = json.loads(info.read_text())
        print(f"  codebase_version : {meta.get('codebase_version')}")
        print(f"  episodes/frames  : {meta.get('total_episodes')} / {meta.get('total_frames')}")
    else:
        # finalize() writes meta/info.json last, so a missing one means the
        # dataset is incomplete even though the call returned.
        print("  WARNING: meta/info.json is missing — the dataset is incomplete.")
        return 1
    if args.push_to_hub:
        # Imported here so a conversion-only run never needs huggingface_hub,
        # and a push-only run never needs lerobot.
        from push_dataset import push

        print()
        code = push(
            dataset_dir=output_dir,
            repo_id=args.push_to_hub,
            private=not args.public,
        )
        if code != 0:
            # The dataset is on disk and valid; only publication failed, so this
            # is worth flagging without discarding the conversion.
            print("\nConversion succeeded; the upload did not. Retry just the push:")
            print(f"    REPO_ID={args.push_to_hub} DATASET={output_dir} "
                  "examples/yam/run/push_dataset.sh")
            return code
        return 0

    print("\nTrain on it with:")
    print(f"    --dataset.repo_id={output_dir.resolve()}")
    print("\nPublish it with:")
    print(f"    REPO_ID=<user>/<name> DATASET={output_dir} "
          "examples/yam/run/push_dataset.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
