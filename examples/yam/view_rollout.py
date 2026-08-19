#!/usr/bin/env python3
"""Load a saved YAM eval rollout into the Rerun viewer.

A rollout on disk is three directories of PNGs plus an ``episode.h5`` of joint
states -- readable, but not something you can *watch*. This replays one (or a
whole session) into Rerun so the three camera views, the 14 joint traces, and
who was driving each step (policy vs. human, for HITL rollouts) all scrub
together on one timeline.

Usage::

    # Newest rollout, straight into the viewer window
    examples/yam/.venv/bin/python examples/yam/view_rollout.py

    # A specific rollout
    examples/yam/.venv/bin/python examples/yam/view_rollout.py \\
        yam_eval_runs/data/session/success/2026-08-03/20260803_001949

    # Every rollout of a session, each as its own recording, no window needed
    examples/yam/.venv/bin/python examples/yam/view_rollout.py \\
        yam_eval_runs/data/session --all --save session.rrd

    # Headless box: serve to a browser / a viewer on your laptop
    examples/yam/.venv/bin/python examples/yam/view_rollout.py --serve

The ``.rrd`` file is self-contained -- copy it off the NUC and open it with
``rerun session.rrd`` anywhere, no rollout data needed alongside it.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import h5py
import numpy as np
from PIL import Image

try:
    import rerun as rr
    import rerun.blueprint as rrb
except ImportError:  # pragma: no cover - dependency guidance
    sys.exit(
        "rerun-sdk is not installed in this venv. Install it with:\n"
        "    examples/yam/.venv/bin/pip install 'rerun-sdk>=0.35'"
    )


# The 14-D state is [left arm, right arm], 6 joints + gripper each -- the same
# layout as norm_stats.json's state_stats and as the /act request payload.
JOINT_NAMES = ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"]
ARMS = ["left", "right"]

# front_camera plays the "top" role the checkpoint was trained on; the PNG
# directories are named after the config's camera keys, not the trained roles.
CAMERA_DIRS = ["front_rgb", "left_rgb", "right_rgb"]

# Distinct hues per arm so the two 7-joint plots don't read as one 14-line mess.
LEFT_COLOR = (0x4F, 0xA3, 0xFF)
RIGHT_COLOR = (0xFF, 0x9E, 0x4F)


def _find_rollouts(root: Path) -> List[Path]:
    """Every directory under ``root`` holding an ``episode.h5``, oldest first.

    Accepts a rollout directory itself, a label directory (``eval/``,
    ``success/``, ``failure/``), or a whole session directory -- the layout
    nests by label then date, so a plain glob is more robust than assuming a
    depth.
    """
    if (root / "episode.h5").is_file():
        return [root]
    # Sort by the rollout directory's own name, which is its YYYYmmdd_HHMMSS
    # timestamp, NOT by full path: labeling moves a rollout under success/ or
    # failure/, and a full-path sort then orders by label ("eval" < "failure" <
    # "success") so the newest rollout is not necessarily last.
    return sorted(
        (p.parent for p in root.rglob("episode.h5")),
        key=lambda d: (d.name, str(d)),
    )


def _log_static_setup() -> None:
    """Series styling: logged once, outside the timeline."""
    for arm, color in zip(ARMS, (LEFT_COLOR, RIGHT_COLOR)):
        for kind, width in (("state", 2.0), ("commanded", 1.0)):
            rr.log(
                f"joints/{arm}/{kind}",
                rr.SeriesLines(
                    names=[f"{arm} {n} ({kind})" for n in JOINT_NAMES],
                    colors=[color] * len(JOINT_NAMES),
                    widths=[width] * len(JOINT_NAMES),
                ),
                static=True,
            )


def _blueprint(cameras: Sequence[str]) -> rrb.Blueprint:
    """Cameras across the top, joint traces underneath.

    Without an explicit blueprint Rerun auto-lays-out the three image streams
    and both joint plots into one column, which is unusable on a laptop screen.
    """
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                *[rrb.Spatial2DView(origin=f"cameras/{c}", name=c.replace("_rgb", ""))
                  for c in cameras],
            ),
            rrb.Horizontal(
                rrb.TimeSeriesView(origin="joints/left", name="left arm"),
                rrb.TimeSeriesView(origin="joints/right", name="right arm"),
            ),
            row_shares=[3, 2],
        ),
        rrb.BlueprintPanel(state="collapsed"),
    )


def _encode_frame(path: Path, quality: int) -> rr.EncodedImage:
    """The frame as Rerun wants it, re-encoded to JPEG unless ``quality`` is 0.

    Rerun embeds image bytes in the recording verbatim, so handing it the
    original PNGs makes the .rrd as large as the rollout: ~115 MB for 17
    seconds, so a 5-minute rollout would be ~2 GB. These are 640x360 frames
    being watched, not measured, so JPEG costs nothing that matters and buys
    roughly a 10x smaller file. ``--image-quality 0`` keeps the PNGs.
    """
    if quality <= 0:
        return rr.EncodedImage(path=path)
    buf = io.BytesIO()
    Image.open(path).save(buf, format="JPEG", quality=quality)
    return rr.EncodedImage(contents=buf.getvalue(), media_type="image/jpeg")


def log_rollout(
    rollout_dir: Path, fps: float, stride: int = 1, image_quality: int = 85
) -> Dict[str, object]:
    """Log one rollout to the active recording. Returns a short summary dict."""
    with h5py.File(rollout_dir / "episode.h5", "r") as f:
        state = np.asarray(f["state"], dtype=np.float64)
        next_state = np.asarray(f["next_state"], dtype=np.float64)
        raw_source = f["source"][:] if "source" in f else None
        instruction = f.attrs.get("language_instruction", "")

    if isinstance(instruction, bytes):
        instruction = instruction.decode()

    # h5py hands back bytes for variable-length strings.
    sources = (
        [s.decode() if isinstance(s, bytes) else str(s) for s in raw_source]
        if raw_source is not None
        else ["policy"] * len(state)
    )

    cameras = [c for c in CAMERA_DIRS if (rollout_dir / c).is_dir()]
    frames = {c: sorted((rollout_dir / c).glob("*.png")) for c in cameras}

    _log_static_setup()
    rr.log(
        "meta",
        rr.TextDocument(
            f"# {rollout_dir.name}\n\n"
            f"- **instruction**: {instruction}\n"
            f"- **steps**: {len(state)}\n"
            f"- **path**: `{rollout_dir}`\n",
            media_type=rr.MediaType.MARKDOWN,
        ),
        static=True,
    )

    last_source: Optional[str] = None
    for step in range(0, len(state), max(1, stride)):
        rr.set_time("step", sequence=step)
        rr.set_time("elapsed", duration=step / fps if fps > 0 else 0.0)

        for cam in cameras:
            paths = frames[cam]
            if step < len(paths):
                rr.log(f"cameras/{cam}", _encode_frame(paths[step], image_quality))

        for arm_idx, arm in enumerate(ARMS):
            sl = slice(arm_idx * 7, arm_idx * 7 + 7)
            rr.log(f"joints/{arm}/state", rr.Scalars(state[step, sl]))
            rr.log(f"joints/{arm}/commanded", rr.Scalars(next_state[step, sl]))

        # Only log on change: one entry per intervention is readable, whereas
        # one per step buries the transitions that actually matter.
        source = sources[step] if step < len(sources) else "policy"
        if source != last_source:
            rr.log(
                "source",
                rr.TextLog(
                    f"{source} control from step {step}",
                    level="INFO" if source == "policy" else "WARN",
                ),
            )
            last_source = source

    counts: Dict[str, int] = {}
    for s in sources:
        counts[s] = counts.get(s, 0) + 1
    return {"steps": len(state), "cameras": cameras, "sources": counts,
            "instruction": instruction}


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Replay YAM eval rollouts in the Rerun viewer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument(
        "path", nargs="?", default="yam_eval_runs/data/session", type=Path,
        help="A rollout directory, or any directory containing them "
             "(default: %(default)s)",
    )
    ap.add_argument("--all", action="store_true",
                    help="Log every rollout found, not just the newest.")
    ap.add_argument("--fps", type=float, default=30.0,
                    help="Control rate used for the 'elapsed' timeline "
                         "(default: %(default)s, matches configs' hz).")
    ap.add_argument("--stride", type=int, default=1,
                    help="Log every Nth step — for a quick look at a long rollout.")
    ap.add_argument("--image-quality", type=int, default=85, metavar="Q",
                    help="JPEG quality for the embedded frames, 1-95 "
                         "(default: %(default)s). 0 embeds the original PNGs "
                         "losslessly, at roughly 10x the file size.")
    ap.add_argument("--save", type=Path,
                    help="Write a self-contained .rrd instead of opening a viewer.")
    ap.add_argument("--serve", action="store_true",
                    help="Serve over gRPC for a viewer elsewhere (headless NUC).")
    args = ap.parse_args()

    root = args.path.expanduser()
    if not root.exists():
        sys.exit(f"No such path: {root}")

    # The viewer window is a native app: on a headless NUC session it would
    # fail to open (or, with a stale DISPLAY, hang), so say what to do instead.
    if not args.save and not args.serve and not os.environ.get("DISPLAY"):
        sys.exit(
            "No DISPLAY — the Rerun viewer window needs one. Either:\n"
            "  --save out.rrd   write a file and open it on a machine with a screen\n"
            "  --serve          host it here and connect a viewer over the network"
        )

    rollouts = _find_rollouts(root)
    if not rollouts:
        sys.exit(f"No episode.h5 found under {root}")
    if not args.all:
        rollouts = rollouts[-1:]

    outputs: List[Path] = []
    print(f"Found {len(rollouts)} rollout(s) to log:")
    for r in rollouts:
        print(f"  {r}")

    cameras = [c for c in CAMERA_DIRS if (rollouts[0] / c).is_dir()]
    blueprint = _blueprint(cameras)

    # One recording per rollout under a shared application id, so the viewer
    # lists them separately instead of overlaying every episode's joint traces
    # on one plot. Explicit RecordingStreams (rather than repeated rr.init)
    # because each needs its own sink and its own flush.
    server_url: Optional[str] = None
    for i, rollout in enumerate(rollouts):
        rec = rr.RecordingStream(
            "molmoact2-yam-rollout",
            recording_id=f"{rollout.parent.name}/{rollout.name}",
        )
        if args.save:
            # Sinks are per-recording and save() truncates, so distinct
            # recordings get numbered files rather than clobbering each other.
            out = args.save if len(rollouts) == 1 else args.save.with_name(
                f"{args.save.stem}_{i:02d}{args.save.suffix or '.rrd'}"
            )
            rec.save(str(out), default_blueprint=blueprint)
            outputs.append(out)
        elif args.serve:
            # Only the first recording starts the server; the rest dial into it,
            # otherwise each would try to bind the same port.
            if server_url is None:
                server_url = rec.serve_grpc(default_blueprint=blueprint)
            else:
                rec.connect_grpc(server_url, default_blueprint=blueprint)
        else:
            # Likewise for the viewer window: spawn one, then feed the rest to it.
            if server_url is None:
                rec.spawn(default_blueprint=blueprint)
                server_url = "rerun+http://127.0.0.1:9876/proxy"
            else:
                rec.connect_grpc(server_url, default_blueprint=blueprint)

        with rec:  # makes rec the active recording for the module-level rr.log
            summary = log_rollout(
                rollout, fps=args.fps, stride=args.stride,
                image_quality=args.image_quality,
            )
        split = "  ".join(f"{k}={v}" for k, v in sorted(summary["sources"].items()))
        print(f"  logged {rollout.name}: {summary['steps']} steps, "
              f"{len(summary['cameras'])} cams, {split}")
        rec.flush()

    if args.save:
        print("\nWrote:")
        for out in outputs:
            print(f"  {out}")
        print(f"Open with:  rerun {outputs[0]}")
        print("The .rrd is self-contained — copy it off the NUC and it still plays.")
    elif args.serve:
        # serve_grpc() returns immediately; without a block the process exits and
        # takes the server with it before anyone can connect.
        print(f"\nServing at {server_url}")
        print("Connect from another machine with:")
        print(f"    rerun --connect {server_url.replace('127.0.0.1', '<nuc-ip>')}")
        print("Ctrl-C to stop.")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            print("\nstopped.")


if __name__ == "__main__":
    main()
