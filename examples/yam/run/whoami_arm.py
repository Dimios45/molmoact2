"""Identify which physical arm is on a given CAN channel, by its gripper.

Opens one CAN channel, cycles that arm's gripper closed and back open once, and
restores the exact starting value. Watch which arm's gripper moves: that is the
arm on the channel you named. This settles the left/right mapping by observation
instead of inference from config labels.

Only the gripper DOF is ever commanded. The six arm joints are re-sent at their
measured positions every tick, so the arm holds still and nothing swings.

    examples/yam/.venv/bin/python examples/yam/run/whoami_arm.py --channel can0
    examples/yam/.venv/bin/python examples/yam/run/whoami_arm.py --channel can1

Stop the eval first: i2rt cannot share a CAN bus between two processes.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

GRIPPER_IDX = 6  # i2rt convention on this DOF: 0 = closed, 1 = open
CLOSED = 0.15  # not fully closed, so nothing is pinched if something is in the jaws
RAMP_S = 1.5
RAMP_STEPS = 45


def _ramp(robot, hold: np.ndarray, start: float, end: float) -> None:
    """Move only the gripper from ``start`` to ``end`` while holding the arm."""
    dt = RAMP_S / RAMP_STEPS
    for alpha in np.linspace(0.0, 1.0, RAMP_STEPS):
        cmd = hold.copy()
        cmd[GRIPPER_IDX] = start + alpha * (end - start)
        robot.command_joint_state(cmd)
        time.sleep(dt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", required=True, help="CAN interface to drive, e.g. can0")
    args = ap.parse_args()

    from gello_min.yam import YAMRobot

    print(f"Opening {args.channel} ...")
    robot = YAMRobot(channel=args.channel)
    hold = np.asarray(robot.get_joint_state(), dtype=float).copy()
    original = float(hold[GRIPPER_IDX])
    print(f"  joints : {np.round(hold[:6], 3)}")
    print(f"  gripper: {original:.3f}   (0 = closed, 1 = open)")
    print(
        f"\nAbout to close and reopen the gripper on {args.channel} ONCE.\n"
        "The six arm joints are held at their current positions; nothing else moves.\n"
        "Watch the robot and note which arm's gripper reacts."
    )
    try:
        if input("Type GO then Enter (anything else aborts): ").strip() != "GO":
            print("Aborted; nothing was commanded.")
            return 1
    except EOFError:
        print("Aborted; nothing was commanded.")
        return 1

    try:
        print("  closing ...")
        _ramp(robot, hold, original, CLOSED)
        time.sleep(0.4)
        print("  reopening ...")
        _ramp(robot, hold, CLOSED, original)
        print(f"\nDone. The arm whose gripper just moved is on {args.channel}.")
        return 0
    except Exception:
        traceback.print_exc()
        return 2
    finally:
        # Leave the arm exactly as found: energized and holding. close() would
        # zero the torques and drop it. os._exit because i2rt's control thread
        # is non-daemon and only stops inside close().
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
