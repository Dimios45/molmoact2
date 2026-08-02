"""Config instantiation + start-position helpers used by the eval launcher.

Trimmed from the upstream ``gello.utils.launch_utils`` to only the two helpers
the MolmoAct eval path needs: ``instantiate_from_dict`` (build a robot from a
``_target_`` config block) and ``move_to_start_position`` (interpolate the
arm(s) to ``agent.start_joints`` between rollouts). The teleop launch manager
and its Dynamixel/ZMQ dependencies are intentionally left out.
"""

import importlib
import time
from typing import Any, Dict, Optional

import numpy as np


def instantiate_from_dict(cfg):
    """Recursively instantiate objects from a ``_target_``-style config dict."""
    if isinstance(cfg, dict) and "_target_" in cfg:
        module_path, class_name = cfg["_target_"].rsplit(".", 1)
        cls = getattr(importlib.import_module(module_path), class_name)
        kwargs = {k: v for k, v in cfg.items() if k != "_target_"}
        return cls(**{k: instantiate_from_dict(v) for k, v in kwargs.items()})
    elif isinstance(cfg, dict):
        return {k: instantiate_from_dict(v) for k, v in cfg.items()}
    elif isinstance(cfg, list):
        return [instantiate_from_dict(v) for v in cfg]
    else:
        return cfg


def move_to_start_position(
    env,
    bimanual: bool = False,
    left_cfg: Optional[Dict[str, Any]] = None,
    right_cfg: Optional[Dict[str, Any]] = None,
):
    """Interpolate the robot to ``agent.start_joints`` if specified in config."""
    if bimanual:
        if right_cfg is None:
            return
        left_start = left_cfg["agent"].get("start_joints")
        right_start = right_cfg["agent"].get("start_joints")
        if left_start is None or right_start is None:
            return
        reset_joints = np.concatenate([np.array(left_start), np.array(right_start)])
    else:
        if (
            "start_joints" not in left_cfg["agent"]
            or left_cfg["agent"]["start_joints"] is None
        ):
            return
        reset_joints = np.array(left_cfg["agent"]["start_joints"])

    curr_joints = env.get_obs()["joint_positions"]
    if reset_joints.shape != curr_joints.shape:
        print("Warning: Mismatch in joint shapes, skipping move_to_start_position.")
        return

    max_delta = (np.abs(curr_joints - reset_joints)).max()
    steps = min(int(max_delta / 0.01), 100)

    print(f"Moving robot to start position: {reset_joints}")
    for jnt in np.linspace(curr_joints, reset_joints, steps):
        env.step(jnt, reset=True)
        time.sleep(0.001)


def move_to_park_position(
    env,
    bimanual: bool = False,
    left_cfg: Optional[Dict[str, Any]] = None,
    right_cfg: Optional[Dict[str, Any]] = None,
) -> None:
    """Interpolate to ``agent.park_joints`` (falling back to ``start_joints``).

    Kept separate from :func:`move_to_start_position` because the two poses have
    different jobs. Episodes start at the pose the policy was trained on, which
    for the YAM checkpoint is a bent posture over the table. Shutdown parks at
    the arm's mechanical rest pose, which is where it is safe to zero the motor
    torques: the arms sag much less from there than from a raised pose.

    Reads joints only, never ``env.get_obs()``: parking often runs right after a
    Ctrl-C, and a camera-server ZMQ request interrupted mid-handshake would raise
    and leave the arms unparked exactly when it matters most.
    """
    cfgs = [c for c in ((left_cfg,) if not bimanual else (left_cfg, right_cfg)) if c]
    if not cfgs:
        return
    target_list = []
    for cfg in cfgs:
        agent = cfg.get("agent") or {}
        pose = agent.get("park_joints") or agent.get("start_joints")
        if pose is None:
            print("Park skipped: no agent.park_joints or agent.start_joints in config.")
            return
        target_list.append(np.asarray(pose, dtype=float))
    target = np.concatenate(target_list)

    curr = np.asarray(env.get_robot_state()["joint_positions"], dtype=float)
    if target.shape != curr.shape:
        print(f"Park skipped: pose {target.shape} vs robot {curr.shape}.")
        return
    # Same cadence as vr-teleop-kit's ramp_to_rest: ~3 s in 90 increments.
    for alpha in np.linspace(0.0, 1.0, 90):
        env.step_command_only(curr + alpha * (target - curr))
