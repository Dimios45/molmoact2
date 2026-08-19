"""MolmoAct eval launcher with VR (Meta Quest) human-in-the-loop handoff.

Structural fork of ``launch_yaml_eval_molmoact.py`` — reuses its env-building
and sub-tick interpolation helpers unchanged, and adds a DAgger-style pause /
teleoperate / resume loop driven by ``vr_teleop_kit``'s ``BiQuestTeleoperator``.

Workflow on the Quest controller:

* Right-**B** pauses the policy — the robot holds its current position.
* Hold **grip** (either hand) to drive that arm directly via VR teleop/IK.
* Release grip to freeze in place again.
* Right-**B** again resumes the policy from wherever the arm ended up (a
  fresh inference call is issued on the next step; no stale action chunk is
  replayed).

Requires the bare ``vr-teleop-kit`` package importable in this environment
(``pip install -e /path/to/vr-teleop-kit``; see ``requirements-vr.txt``) and a
running ``vr-teleop-relay`` reachable at ``--ws-url``.

CLI::

    python examples/yam/launch_yaml_eval_molmoact_vr.py \
        --left_config_path examples/yam/configs/yam_left.yaml \
        --right_config_path examples/yam/configs/yam_right.yaml \
        --ws-url wss://127.0.0.1:8443/ws \
        -n 10
"""

from __future__ import annotations

import atexit
import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
import tyro
from omegaconf import OmegaConf

from eval_utils import (
    EvalRolloutSaver,
    LiveCameraView,
    RolloutOutcome,
    convert_session_subprocess,
    move_rollout,
    prompt_instruction,
    resolve_label,
)
from gello_min.env import RobotEnv
from gello_min.launch_utils import move_to_park_position, move_to_start_position
from gello_min.logging_utils import log_collect_demos
from molmoact_client import MolmoAct, MolmoActLocal
from session_log import (
    format_duration,
    is_hardware_fault,
    log_chunk,
    start_session_log,
)

from launch_yaml_eval_molmoact import _build_env, dynamic_smoothing

from vr_teleop_kit.lerobot.bi_quest_teleop import BiQuestTeleoperator, BiQuestTeleoperatorConfig
from vr_teleop_kit.lerobot.cli import parse_rest_pose_env


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
DEVICE = os.environ.get("LEROBOT_TEST_DEVICE", "cuda") if torch.cuda.is_available() else "cpu"

ARM_DOFS = 6


# ---------------------------------------------------------------------------
# atexit parking (same pattern as the base launcher)
# ---------------------------------------------------------------------------

_env: Optional[RobotEnv] = None
_bimanual: bool = False
_left_cfg: Optional[Dict[str, Any]] = None
_right_cfg: Optional[Dict[str, Any]] = None
_teleop: Optional[BiQuestTeleoperator] = None
_cleanup_done: bool = False
_motion_armed: bool = False  # set True only after motion is confirmed/started
_already_parked: bool = False  # set once the arms are at the rest pose
_power_off_on_exit: bool = False  # set from --power-off-on-exit
POWER_OFF_GRACE_S = 3.0  # seconds to cancel de-energizing with Ctrl-C


def _display_available() -> bool:
    """True when a GUI window can actually be opened.

    cv2 here is built against Qt5, and Qt does not raise when it cannot reach a
    display: it calls abort(), taking the whole session down with
    "qt.qpa.xcb: could not connect to display". That is unrecoverable from
    Python, so the only safe approach is to look before opening a window.
    """
    # WAYLAND_DISPLAY is deliberately NOT accepted on its own: this cv2 ships a
    # single Qt platform plugin, libqxcb.so, so it can only ever talk X11. On a
    # Wayland session it reaches the display through XWayland, which is exactly
    # what setting DISPLAY indicates. Treating WAYLAND_DISPLAY as sufficient
    # made this function return True on a Wayland desktop with no DISPLAY, and
    # cv2 then abort()ed mid-rollout -- the precise failure this guard exists to
    # prevent.
    disp = os.environ.get("DISPLAY", "")
    if not disp:
        return False
    m = re.match(r"^:(\d+)", disp)
    if m:  # local display -- require the socket to actually exist
        return Path(f"/tmp/.X11-unix/X{m.group(1)}").exists()
    return True  # remote form like host:0; assume reachable


def _park_now() -> None:
    """Ramp the arms to the rest pose as soon as the last episode ends.

    Called before the LeRobot conversion, which takes minutes: parking
    afterwards left both arms holding the last policy pose for the whole
    encode, which is needless load on the joints (the elbows pull several amps)
    and needless risk with nobody watching. The arms reach a safe, low-effort
    pose first; the encode then happens with the robot already settled.
    """
    global _already_parked
    if _already_parked or _env is None or not _motion_armed:
        return
    print("\nParking robot at the rest pose...")
    try:
        move_to_park_position(_env, _bimanual, _left_cfg, _right_cfg)
        _already_parked = True
        print("Arms at the rest pose, holding.")
    except Exception as exc:  # noqa: BLE001 — never let parking lose the dataset
        logger.warning("Parking failed: %s", exc)


def _park_robot() -> None:
    """atexit hook: disconnect the teleop and park the arm(s), regardless of exit path.

    Only parks if motion was ever armed — so aborting at the pre-motion
    confirmation prompt exits without commanding the arm at all."""
    global _cleanup_done
    if _cleanup_done or _env is None:
        return
    _cleanup_done = True
    if _teleop is not None:
        try:
            _teleop.disconnect()
        except Exception as exc:  # noqa: BLE001 — best-effort cleanup
            logger.warning("Teleop disconnect failed: %s", exc)
    if not _motion_armed:
        # Do not move the arm — that is the GO gate's promise. But building the
        # robot energized the motors and started i2rt's non-daemon control
        # thread, which keeps the interpreter alive; de-energizing releases it
        # and restores the pre-run state.
        print("No motion was armed — exiting without commanding the arm.")
        try:
            close = getattr(_env.robot() if _env is not None else None, "close", None)
            if close is not None:
                close()
                print("  arms de-energized.")
        except Exception as exc:  # noqa: BLE001 — best-effort cleanup
            logger.warning("Power-off failed: %s", exc)
        return
    if _already_parked:
        # The session parked before converting, so there is nothing to move.
        print("Arms already at the rest pose.")
    else:
        print("Parking robot at the rest pose...")
        try:
            move_to_park_position(_env, _bimanual, _left_cfg, _right_cfg)
        except Exception as exc:  # noqa: BLE001 — best-effort cleanup
            logger.warning("Parking failed: %s", exc)

    if not _power_off_on_exit:
        # Leave the motors enabled so both arms hold the rest pose and stay in
        # their healthy (green) state. close() only stops the comm loop and
        # shuts the CAN interface -- it never explicitly disables the motors --
        # so after it the arms drift into a command-less state and can fault
        # (red blink). Whichever arm is closed first sits that way longest,
        # which is why the two ended up looking different.
        #
        # os._exit because i2rt's control thread is non-daemon and only stops
        # inside close(): a normal return would hang in threading._shutdown
        # waiting for a thread we are deliberately keeping alive. Everything
        # that needed flushing (rollouts, dataset conversion) is already done.
        print("Arms parked at the rest pose, holding, motors still enabled.")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    # Ramp to the rest pose, then de-energize. The grace window exists because i2rt's
    # close() zeroes all motor torques, so the arms stop being held and can sag
    # from the home pose: the operator gets a few seconds to intervene before
    # that happens.
    try:
        print(
            f"\nArms at the rest pose. Powering off in {POWER_OFF_GRACE_S:.0f}s "
            "(motor torques -> 0, arms no longer held).\n"
            "  Press Ctrl-C now to keep them energized and holding instead."
        )
        time.sleep(POWER_OFF_GRACE_S)
    except KeyboardInterrupt:
        print("Power-off cancelled — arms stay energized, holding the rest pose.")
        return
    print("Powering off (motor torques -> 0) ...")
    try:
        close = getattr(_env.robot() if _env is not None else None, "close", None)
        if close is None:
            print("  robot exposes no close(); arms remain energized.")
        else:
            close()
            print("  arms de-energized.")
    except Exception as exc:  # noqa: BLE001 — best-effort cleanup
        logger.warning("Power-off failed: %s", exc)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@dataclass
class VrIkOverrides:
    """Mirrors vr_teleop_kit.lerobot.cli's argparse IK fields as a tyro nested
    dataclass (argparse's add_ik_cli_args/ik_kwargs_from_args can't be bridged
    into tyro directly). All None => BiQuestTeleoperatorConfig's own defaults
    apply untouched."""

    lam: Optional[float] = None
    lam0: Optional[float] = None
    w0: Optional[float] = None
    mu: Optional[float] = None
    lam_rot: Optional[float] = None
    lam0_rot: Optional[float] = None
    w0_rot: Optional[float] = None
    rot_reach_limit: Optional[float] = None
    pos_reach_limit: Optional[float] = None
    rot_err_hold: Optional[float] = None
    scale_translation: Optional[float] = None
    scale_rotation: Optional[float] = None
    pose_filter_alpha: Optional[float] = None


def _ik_kwargs(ik: VrIkOverrides) -> Dict[str, float]:
    """Pluck the IK fields the operator set on the CLI; omit unset (None) so
    the BiQuestTeleoperatorConfig default applies."""
    return {f.name: getattr(ik, f.name) for f in fields(ik) if getattr(ik, f.name) is not None}


@dataclass
class Args:
    left_config_path: str
    """Path to the left arm configuration YAML file."""

    right_config_path: Optional[str] = None
    """Path to the right arm configuration YAML file (for bimanual operation)."""

    num_episodes: Annotated[int, tyro.conf.arg(aliases=("-n",))] = 1
    """How many episodes (rollouts) to run in this session."""

    count_human_time: bool = False
    """Charge time spent paused/correcting against --episode-time-s.

    By default --episode-time-s counts autonomous policy time only, so a
    correction can never time an episode out mid-intervention and the wall
    duration of a rollout is unbounded. With this flag the budget becomes the
    whole rollout: 120 s means 120 s of policy AND correction combined, not
    120 s of each. The pause button keeps working right up to the moment the
    budget runs out -- the rollout simply ends, it never force-resumes, so the
    operator never loses the ability to intervene."""

    episode_time_s: float = 0.0
    """Wall-clock limit for a single episode, in seconds. 0 = no limit (run
    until a cv2 keypress or the config's max_steps). Time spent paused for a
    human correction does NOT count against it — only autonomous policy time
    does, so a long intervention cannot time the episode out."""

    transport: Literal["jpeg", "raw"] = "jpeg"
    """Wire format for camera frames. 'jpeg' (q95) measured 0.22 s per
    inference on this Wi-Fi rig vs 0.51 s for 'raw'."""

    jpeg_quality: int = 95
    """JPEG quality when --transport jpeg."""

    ws_url: str = "ws://127.0.0.1:8443/ws"
    """WebSocket URL of the vr-teleop-relay (use wss:// if the relay serves TLS)."""

    teleop_freq_hz: float = 100.0
    """Control loop rate (Hz) while paused/teleoperating. Lower than
    teleop_bi_yam.py's 200 Hz default since each tick here also does two
    camera reads (env.get_obs()), unlike a pure-joint teleop loop."""

    connect_timeout_s: float = 5.0
    """How long to wait for the initial WS handshake in teleop.connect()."""

    sim: bool = False
    """Run against i2rt MuJoCo sim robots (no CAN / no hardware). Forces sim
    regardless of the config's robot block. Use this to validate the whole
    pause/teleop/resume flow safely before ever powering the arms. Also
    auto-enables --viewer-publish so vr-teleop-kit's tools/viewer_client.py
    renders the sim arm during policy control too."""

    no_policy: bool = False
    """Teleop-only sanity loop: skip the MolmoAct policy, camera server, and
    live viewer entirely. The arm holds position until you pause (right-B) and
    grip to move it. Needs only the relay + Quest (+ --sim). The smallest,
    safest first test of the VR handoff. Implies no data recording."""

    max_joint_step_rad: float = 0.3
    """SAFETY clamp: each policy step, the commanded target for any single
    joint is capped to within this many radians of the current measured
    position, so one bad/outlier action can't lunge the arm. 0 disables.
    Applies to policy motion only (teleop is already reach-limited)."""

    viewer_publish: bool = False
    """Publish the follower's measured pose to the relay every step so
    tools/viewer_client.py tracks the real arm during policy control, not just
    teleop. Auto-enabled by --sim; harmless (extra WS traffic) on hardware."""

    require_confirm: bool = True
    """On hardware (not --sim), require one Space key before any arm motion.
    Set False only for unattended runs you have separately made safe."""

    power_off_on_exit: bool = False
    """De-energize after parking. Off by default so both arms park at the rest
    pose and keep holding it in their healthy state; close() zeroes all motor
    torques and the arms then sag and can fault. Matches the autonomous
    launcher."""

    ik: VrIkOverrides = field(default_factory=VrIkOverrides)


# ---------------------------------------------------------------------------
# Joint-vector <-> teleop-dict conversion
# ---------------------------------------------------------------------------


def _joint_vec_to_teleop_dict(joint_positions: np.ndarray) -> Dict[str, float]:
    """14-vector [L_j1..L_j6, L_grip, R_j1..R_j6, R_grip] (i2rt convention:
    0=closed, 1=open) -> BiQuestTeleoperator dict ({hand}_joint_{1..6}.pos
    rad, {hand}_gripper.pos 0=open..1=closed). Used to build the seed dict
    for seed_qpos_from_obs()."""
    jp = np.asarray(joint_positions, dtype=float)
    assert jp.shape == (14,), f"expected a 14-vector, got {jp.shape}"
    out: Dict[str, float] = {}
    for hand, off in (("left", 0), ("right", 7)):
        for j in range(ARM_DOFS):
            out[f"{hand}_joint_{j + 1}.pos"] = float(jp[off + j])
        i2rt_gripper = float(jp[off + 6])  # 0=closed..1=open
        out[f"{hand}_gripper.pos"] = 1.0 - i2rt_gripper  # -> 0=open..1=closed
    return out


def _teleop_action_to_joint_vec(action: Dict[str, float]) -> np.ndarray:
    """Inverse of ``_joint_vec_to_teleop_dict``: BiQuestTeleoperator.get_action()
    dict -> flat 14-vector i2rt-convention command (gripper flipped back)."""
    out = np.zeros(14, dtype=np.float32)
    for hand, off in (("left", 0), ("right", 7)):
        for j in range(ARM_DOFS):
            out[off + j] = float(action[f"{hand}_joint_{j + 1}.pos"])
        teleop_gripper = float(np.clip(action[f"{hand}_gripper.pos"], 0.0, 1.0))
        out[off + 6] = 1.0 - teleop_gripper
    return out


# ---------------------------------------------------------------------------
# Inner loop
# ---------------------------------------------------------------------------


def dynamic_smoothing_vr(
    env: RobotEnv,
    target_joints: np.ndarray,
    teleop: BiQuestTeleoperator,
    max_joint_step_rad: Optional[float] = None,
) -> Dict[str, Any]:
    """Copy of ``dynamic_smoothing`` that bails out of the sub-tick
    interpolation early if the operator presses pause mid-interpolation, so
    the pause response isn't stuck behind a (possibly multi-second, up to
    100-substep) joint move already in flight.

    ``max_joint_step_rad`` (when > 0) clamps ``target_joints`` so no single
    joint is commanded more than that many radians away from the current
    measured position — a safety limit so one outlier policy action can't
    lunge the arm. The policy still converges over subsequent steps."""
    curr_joints = env.get_robot_state()["joint_positions"]
    target_joints = np.asarray(target_joints, dtype=float)
    if max_joint_step_rad and max_joint_step_rad > 0.0:
        lo = curr_joints - max_joint_step_rad
        hi = curr_joints + max_joint_step_rad
        clamped = np.clip(target_joints, lo, hi)
        if not np.array_equal(clamped, target_joints):
            logger.warning(
                "[safety] policy target clamped to +/-%.2f rad/step (max requested "
                "delta was %.2f rad)",
                max_joint_step_rad,
                float(np.abs(curr_joints - target_joints).max()),
            )
        target_joints = clamped
    max_delta = float(np.abs(curr_joints - target_joints).max())
    steps = min(int(max_delta / 0.01), 100)
    if steps <= 1:
        env.step_command_only(target_joints)
    else:
        for jnt in np.linspace(curr_joints, target_joints, steps):
            env.step_command_only(jnt)
            time.sleep(0.001)
            if teleop.is_pause_pressed():
                break
    return env.get_obs()


def _infer_watching_pause(
    policy: MolmoAct, input_dict: Any, teleop: BiQuestTeleoperator, poll_hz: float = 50.0
) -> Tuple[Optional[List[Any]], bool]:
    """Run ``policy.inference`` in a worker thread while polling the pause
    button, so a right-B press *during* the (multi-second) inference call is
    not lost.

    The HTTP inference call can't be cancelled, so the chunk still finishes;
    we return ``(actions, pause_seen)`` and the caller honors the pause
    instead of executing the fresh chunk. Without this, the control loop is
    blocked inside inference() and only samples the button between calls.

    ``pause_seen`` fires on a *fresh* press (release->press edge) during the
    call, not on a button already held when inference began — otherwise the B
    press the operator used to RESUME (still held as the next inference starts)
    would be misread as an immediate new pause, ping-ponging pause/resume."""
    result: Dict[str, Any] = {}
    error: Dict[str, BaseException] = {}

    def _run() -> None:
        try:
            result["actions"] = policy.inference(input_dict)["actions"]
        except BaseException as exc:  # noqa: BLE001 — re-raised on the caller thread
            error["exc"] = exc

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    pause_seen = False
    prev = teleop.is_pause_pressed()  # button state at inference start (may still be held)
    period = 1.0 / max(1.0, poll_hz)
    while th.is_alive():
        cur = teleop.is_pause_pressed()
        if cur and not prev:      # rising edge only: a genuinely new press
            pause_seen = True
        prev = cur
        time.sleep(period)
    th.join()
    if "exc" in error:
        raise error["exc"]
    return result.get("actions"), pause_seen


def run_one_rollout_vr(
    env: RobotEnv,
    policy: MolmoAct,
    saver: EvalRolloutSaver,
    instruction: str,
    rollout_idx: int,
    num_rollouts: int,
    max_steps: int,
    live_view: LiveCameraView,
    teleop: BiQuestTeleoperator,
    teleop_period_s: float,
    max_joint_step_rad: float = 0.0,
    viewer_publish: bool = False,
    episode_time_s: float = 0.0,
    count_human_time: bool = False,
) -> RolloutOutcome:
    """Execute one rollout with a pause/teleoperate/resume state machine.

    ``mode`` is "policy" or "paused"; each outer-loop iteration executes
    exactly one of the two branches (the paused branch ends in ``continue``),
    so the robot is never driven from both the policy and the teleop in the
    same tick. Only policy-driven ticks count against ``max_steps`` — time
    spent paused/teleoperating is free.

    End conditions (checked in both modes):

    * ``cv2`` keypress ``y`` -> success (labeled)
    * ``cv2`` keypress ``n`` -> failure (labeled)
    * ``cv2`` keypress ``q`` -> quit (no label; rollout stays in ``eval/``)
    * policy step >= ``max_steps`` -> timeout (stdin prompt afterwards)
    """
    chunk_size = max(1, int(policy.get_action_horizon()))
    action_chunk: Optional[List[Any]] = None
    chunk_offset = 0
    total_policy_steps = 0
    mode = "policy"
    last_pause_btn = False
    # Only autonomous policy time counts against --episode-time-s. Time the
    # operator spends paused correcting the arm is deliberately free, so a long
    # intervention can never time the episode out mid-correction.
    policy_time_s = 0.0
    # Wall time spent paused/correcting, bounded by --human-time-budget-s.
    human_time_s = 0.0

    while total_policy_steps < max_steps:
        pause_btn = teleop.is_pause_pressed()
        rising_edge = pause_btn and not last_pause_btn
        last_pause_btn = pause_btn

        if rising_edge:
            if mode == "policy":
                seed = _joint_vec_to_teleop_dict(env.get_robot_state()["joint_positions"])
                teleop.seed_qpos_from_obs(seed)
                teleop.publish_state()
                mode = "paused"
                print(
                    f"\n  >> PAUSED at step {total_policy_steps} — hold grip to teleoperate,"
                    " right-B to resume",
                    flush=True,
                )
            else:
                mode = "policy"
                action_chunk = None  # force a fresh policy.inference() next tick
                chunk_offset = 0
                teleop.publish_state()
                print(f"  >> RESUMED policy control at step {total_policy_steps}\n", flush=True)

        if mode == "paused":
            t0 = time.perf_counter()
            obs_pre = env.get_obs()
            action = teleop.get_action()
            # While the operator hasn't squeezed grip yet, get_action() returns
            # the frozen seeded pose verbatim (BiQuestTeleoperator only updates
            # qpos while that arm is engaged) — so "hold position" and "drive
            # from teleop" are the same call, no special-casing needed.
            env.step_command_only(_teleop_action_to_joint_vec(action))
            obs_post = env.get_obs()
            saver.add_step(obs_pre=obs_pre, obs_post=obs_post, source="human")

            key = live_view.update(
                obs=obs_pre,
                rollout_idx=rollout_idx,
                num_rollouts=num_rollouts,
                step=total_policy_steps,
                max_steps=max_steps,
                instruction=f"[PAUSED/VR] {instruction}",
            )
            if key == "y":
                return RolloutOutcome(end_reason="success", last_step=total_policy_steps)
            if key == "n":
                return RolloutOutcome(end_reason="failure", last_step=total_policy_steps)
            if key == "q":
                return RolloutOutcome(end_reason="quit", last_step=total_policy_steps)

            elapsed = time.perf_counter() - t0
            if elapsed < teleop_period_s:
                time.sleep(teleop_period_s - elapsed)
            spent = time.perf_counter() - t0
            human_time_s += spent
            if count_human_time:
                # One budget for the whole rollout: correcting spends it too.
                policy_time_s += spent
                if episode_time_s > 0 and policy_time_s >= episode_time_s:
                    print(
                        f"\n  >> episode budget spent while correcting "
                        f"({policy_time_s:.0f}s of {episode_time_s:.0f}s, "
                        f"{human_time_s:.0f}s of it human) — ending rollout."
                    )
                    return RolloutOutcome(end_reason="timeout", last_step=total_policy_steps)
            continue

        # ---- mode == "policy" ----
        if episode_time_s > 0 and policy_time_s >= episode_time_s:
            print(
                f"  episode budget reached: {policy_time_s:.0f}s of "
                + ("policy + human time" if count_human_time else "autonomous policy time")
            )
            return RolloutOutcome(end_reason="timeout", last_step=total_policy_steps)
        tick_t0 = time.perf_counter()

        if action_chunk is None:
            obs_for_policy = env.get_obs()
            input_dict = policy.prepare_input(obs_for_policy, instruction)
            action_chunk, paused_during = _infer_watching_pause(policy, input_dict, teleop)
            chunk_offset = 0
            # Same readout as the autonomous launcher, plus how much of the
            # episode budget the operator has left. Paused time is free, so the
            # remaining budget only ticks down under policy control.
            budget_left = (episode_time_s - policy_time_s) if episode_time_s > 0 else 0.0
            log_chunk(
                policy,
                total_policy_steps,
                max_steps,
                time.perf_counter() + budget_left if episode_time_s > 0 else None,
                episode_time_s,
            )
            # Honor a pause pressed *during* the (multi-second) inference call:
            # drop into paused/teleop mode instead of executing the fresh chunk.
            if paused_during:
                seed = _joint_vec_to_teleop_dict(env.get_robot_state()["joint_positions"])
                teleop.seed_qpos_from_obs(seed)
                teleop.publish_state()
                mode = "paused"
                action_chunk = None
                chunk_offset = 0
                last_pause_btn = teleop.is_pause_pressed()  # avoid a spurious rising edge
                print(
                    f"\n  >> PAUSED (right-B during inference) at step {total_policy_steps}"
                    " — hold grip to teleoperate",
                    flush=True,
                )
                continue

        action = np.asarray(action_chunk[chunk_offset])
        obs_pre = env.get_obs()
        obs_post = dynamic_smoothing_vr(env, action, teleop, max_joint_step_rad) or obs_pre
        saver.add_step(obs_pre=obs_pre, obs_post=obs_post, source="policy")

        # Mirror the follower's new pose to the relay so viewer_client.py
        # tracks the arm during policy control too. seed_qpos_from_obs
        # force-disengages the clutch (see its docstring), so this can't leak
        # into the next teleop intervention.
        if viewer_publish:
            teleop.seed_qpos_from_obs(
                _joint_vec_to_teleop_dict(np.asarray(obs_post["joint_positions"]))
            )
            teleop.publish_state()

        key = live_view.update(
            obs=obs_pre,
            rollout_idx=rollout_idx,
            num_rollouts=num_rollouts,
            step=total_policy_steps + 1,
            max_steps=max_steps,
            instruction=instruction,
        )
        if key == "y":
            return RolloutOutcome(end_reason="success", last_step=total_policy_steps + 1)
        if key == "n":
            return RolloutOutcome(end_reason="failure", last_step=total_policy_steps + 1)
        if key == "q":
            return RolloutOutcome(end_reason="quit", last_step=total_policy_steps + 1)

        chunk_offset += 1
        total_policy_steps += 1
        policy_time_s += time.perf_counter() - tick_t0
        if chunk_offset >= chunk_size:
            action_chunk = None  # next tick fetches a fresh chunk; offset resets to 0

    return RolloutOutcome(end_reason="timeout", last_step=max_steps)


# ---------------------------------------------------------------------------
# Session driver
# ---------------------------------------------------------------------------


def run_session_vr(
    env: RobotEnv,
    policy: MolmoAct,
    left_cfg: Dict[str, Any],
    right_cfg: Optional[Dict[str, Any]],
    bimanual: bool,
    num_rollouts: int,
    teleop: BiQuestTeleoperator,
    teleop_period_s: float,
    max_joint_step_rad: float = 0.0,
    viewer_publish: bool = False,
    episode_time_s: float = 0.0,
    count_human_time: bool = False,
) -> None:
    """Drive ``num_rollouts`` rollouts with VR pause/teleop/resume; convert the
    labeled set to LeRobot at the end. Catches ``KeyboardInterrupt`` so an
    in-progress rollout still gets flushed (as incomplete, with ``err.md``)."""
    storage = left_cfg["storage"]
    base_save_dir = Path(storage["base_dir"]) / "data" / storage["task_directory"]
    max_steps = int(left_cfg.get("max_steps", 1000))
    last_prompt = storage.get("language_instruction") or ""

    eval_cfg = left_cfg.get("eval") or {}
    cam_srv_cfg = eval_cfg.get("camera_server") or {}
    pub_endpoint = cam_srv_cfg.get("pub_endpoint") if cam_srv_cfg.get("enabled") else None
    # pub_endpoint deliberately unused: it selects LiveCameraView's "thread"
    # mode, which drives cv2 from a daemon thread. This OpenCV is built against
    # Qt5, whose GUI must run on the main thread, so thread mode deadlocks
    # silently — no window, no error. Inference is ~0.2 s now (JPEG + CUDA
    # graphs), so a main-thread window barely stutters where it used to freeze
    # for 9-16 s, which is what thread mode was working around.
    _ = pub_endpoint
    live_view = LiveCameraView(
        enabled=bool(eval_cfg.get("live_view_enabled", True)) and _display_available(),
        pub_endpoint=None,
        recv_timeout_ms=int(cam_srv_cfg.get("recv_timeout_ms", 100)),
    )

    if not _display_available():
        print("[view] No display detected (DISPLAY unset) — running headless, no cv2 window.\n"
              "       Label episodes at the stdin prompt instead of with y/n/q.\n"
              "       For the live view, run from a desktop terminal or: export DISPLAY=:1")

    session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    labeled_rollouts: List[Path] = []
    saver: Optional[EvalRolloutSaver] = None
    outcome: Optional[RolloutOutcome] = None

    try:
        for rollout_idx in range(num_rollouts):
            move_to_start_position(env, bimanual, left_cfg, right_cfg)
            instruction = prompt_instruction(rollout_idx, num_rollouts, last_prompt)
            last_prompt = instruction

            rollout_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            rollout_dir = base_save_dir / "eval" / rollout_timestamp
            saver = EvalRolloutSaver(
                rollout_dir=rollout_dir,
                instruction=instruction,
                max_workers=int(storage.get("saver_max_workers", 2)),
                png_compress_level=int(storage.get("png_compress_level", 1)),
            )

            print(f"\n--- Rollout {rollout_idx + 1}/{num_rollouts} ---")
            print(f"  instruction: {instruction}")
            print(f"  rollout_dir: {rollout_dir}")
            print("  VR: right-B pauses the policy; hold grip to teleoperate; right-B resumes.")

            rollout_t0 = time.perf_counter()
            try:
                outcome = run_one_rollout_vr(
                    env=env,
                    policy=policy,
                    saver=saver,
                    instruction=instruction,
                    rollout_idx=rollout_idx,
                    num_rollouts=num_rollouts,
                    max_steps=max_steps,
                    live_view=live_view,
                    teleop=teleop,
                    teleop_period_s=teleop_period_s,
                    max_joint_step_rad=max_joint_step_rad,
                    viewer_publish=viewer_publish,
                    episode_time_s=episode_time_s,
                    count_human_time=count_human_time,
                )
            except Exception as exc:  # noqa: BLE001
                # Flush before anything else: a motor fault mid-rollout used to
                # unwind past here and take the whole trajectory with it, since
                # only KeyboardInterrupt was caught below. Thousands of recorded
                # steps were lost that way once already.
                saver.flush()
                saver.write_err(reason=repr(exc), step=saver.num_steps)
                logger.exception("Rollout %d failed: %s", rollout_idx + 1, exc)
                # Say which it was: a partial trajectory is worth keeping, an
                # empty one only has err.md and should not read as "saved".
                if saver.num_steps:
                    print(f"  -> rollout FAILED after {saver.num_steps} steps; "
                          "partial data saved")
                else:
                    print("  -> rollout FAILED before any step was recorded; "
                          "only err.md written")
                print(f"     {rollout_dir}")
                if is_hardware_fault(exc):
                    print(
                        "\n  This looks like a robot/CAN fault, so the session stops here"
                        " rather than\n  starting another rollout into a broken bus."
                        " Check the arms with:\n"
                        "      examples/yam/.venv/bin/python examples/yam/run/arm_health.py"
                    )
                    break
                saver, outcome = None, None
                continue

            wall_s = time.perf_counter() - rollout_t0
            counts = saver.source_counts
            saver.flush()
            n_pol, n_hum = counts.get("policy", 0), counts.get("human", 0)
            pct = n_hum / (n_pol + n_hum) * 100 if (n_pol + n_hum) else 0.0
            print(
                f"  ended: {outcome.end_reason}  |  {n_pol} policy + {n_hum} human steps "
                f"({pct:.0f}% corrected) in {format_duration(wall_s)}"
            )
            label = resolve_label(outcome)
            if label is not None:
                new_path = move_rollout(rollout_dir, label, base_save_dir)
                labeled_rollouts.append(new_path)
                print(f"  -> labeled '{label}': {new_path}")
            else:
                print(f"  -> kept in eval/: {rollout_dir}")

            saver = None
            outcome = None
    except KeyboardInterrupt:
        print("\n[interrupt] Ctrl-C received — saving incomplete rollout, then converting...")
        if saver is not None:
            try:
                saver.flush()
                saver.write_err(
                    reason="KeyboardInterrupt",
                    step=outcome.last_step if outcome else saver.num_steps,
                )
                print(f"  -> incomplete rollout saved: {saver.rollout_dir}")
            except Exception as exc:  # noqa: BLE001 — best-effort cleanup
                logger.exception("Failed to flush incomplete rollout: %s", exc)
    finally:
        live_view.close()
        # Park first, convert second. Conversion is minutes of ffmpeg; the arms
        # should not be holding the last policy pose for all of it.
        _park_now()
        _convert_if_any(labeled_rollouts, base_save_dir, session_timestamp, left_cfg)


def _convert_if_any(
    labeled_rollouts: List[Path],
    base_save_dir: Path,
    session_timestamp: str,
    left_cfg: Dict[str, Any],
) -> None:
    """Best-effort LeRobot conversion of this session's labeled rollouts.

    Runs out of process in examples/yam/.venv-lerobot — see
    convert_session_subprocess for why it cannot happen in this interpreter.
    """
    if not labeled_rollouts:
        print("\n[session] No labeled rollouts this session — nothing to convert.")
        return

    output_dir = base_save_dir / "eval_lerobot_v30" / session_timestamp
    result = convert_session_subprocess(
        session_rollout_dirs=labeled_rollouts,
        output_dir=output_dir,
        # The converter reads fps/vcodec/action_mode from the same config the
        # session ran with, so its defaults can't drift from this launcher's.
        config_path=Path(left_cfg["_config_path"]) if left_cfg.get("_config_path") else None,
    )
    if result is not None:
        print(f"[session] LeRobot v3.0 dataset: {result}")


# ---------------------------------------------------------------------------
# Safety + teleop-only helpers
# ---------------------------------------------------------------------------


def _confirm_hardware_motion(sim: bool, require_confirm: bool) -> None:
    """Require one Space key before motion on real hardware.

    The key is read in cbreak mode, so Space starts immediately without
    requiring Enter. Any other key, EOF, or an unavailable terminal aborts
    before ``_motion_armed`` is set.
    """
    if sim or not require_confirm:
        return
    import sys
    import termios
    import tty

    print("\n" + "=" * 66)
    print(" HARDWARE MODE — the arms are about to MOVE: first to the start")
    print(" pose, then under policy control. Clear the workspace and keep a")
    print(" hand on the e-stop. Validate in --sim first if you haven't.")
    print("=" * 66)
    print(" Press SPACE to start; any other key aborts.", flush=True)
    key = ""
    try:
        if sys.stdin.isatty():
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
            try:
                tty.setcbreak(fd)
                key = sys.stdin.read(1)
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        else:
            key = sys.stdin.read(1)
    except (EOFError, OSError, termios.error):
        key = ""
    if key != " ":
        raise SystemExit("Aborted before any motion (Space not pressed).")
    print("Space accepted — starting.")


def run_teleop_only(
    env: RobotEnv, teleop: BiQuestTeleoperator, teleop_period_s: float
) -> None:
    """Teleop-only sanity loop: no policy, no cameras, no recording.

    Hold grip on either hand to drive that arm; release to hold; Ctrl-C to
    exit. Each tick calls ``teleop.get_action()``, which also broadcasts
    ``ik_state`` so ``tools/viewer_client.py`` renders the arm. The smallest,
    safest first check that VR control maps sanely to the arm."""
    print("\n[teleop-only] Hold grip to move each arm; release to hold in place.")
    print("[teleop-only] Watch it live:  python tools/viewer_client.py  (in vr-teleop-kit)")
    print("[teleop-only] Ctrl-C to finish.\n")
    try:
        while True:
            t0 = time.perf_counter()
            action = teleop.get_action()
            env.step_command_only(_teleop_action_to_joint_vec(action))
            elapsed = time.perf_counter() - t0
            if elapsed < teleop_period_s:
                time.sleep(teleop_period_s - elapsed)
    except KeyboardInterrupt:
        print("\n[teleop-only] done.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    atexit.register(_park_robot)

    args = tyro.cli(Args)
    if args.num_episodes < 1:
        raise SystemExit("--num-episodes must be >= 1")

    env, left_cfg, right_cfg, bimanual = _build_env(args)

    global _env, _bimanual, _left_cfg, _right_cfg, _teleop, _motion_armed, _power_off_on_exit
    _env = env
    _bimanual = bimanual
    _left_cfg = left_cfg
    _right_cfg = right_cfg
    _power_off_on_exit = args.power_off_on_exit

    storage = left_cfg["storage"]
    log_path = start_session_log(
        Path(storage["base_dir"]) / "data" / storage["task_directory"], tag="hitl"
    )

    viewer_publish = bool(args.viewer_publish or args.sim)
    print("=" * 72)
    print(f"Robot mode : {'SIM (i2rt MuJoCo — no hardware)' if args.sim else 'HARDWARE'}")
    print(f"Robot      : {env.robot().__class__.__name__}")
    print(f"Control    : {left_cfg.get('hz', 30)} Hz, max_steps={left_cfg.get('max_steps', 1000)}")
    budget = (
        f"{args.episode_time_s:.0f}s policy time each" if args.episode_time_s > 0
        else "no time limit"
    )
    print(f"Session    : {args.num_episodes} rollouts, {budget}")
    if log_path:
        print(f"Session log: {log_path}")
    print("=" * 72)

    # Rest pose: LEFT_REST_POSE/RIGHT_REST_POSE env vars (same convention as
    # vr-teleop-kit/examples/teleop_bi_yam.py) falling back to each config's
    # agent.start_joints[:6].
    left_fallback = list(left_cfg.get("agent", {}).get("start_joints", [0.0] * 7))[:6] or [0.0] * 6
    right_fallback = (
        list(right_cfg.get("agent", {}).get("start_joints", [0.0] * 7))[:6]
        if right_cfg is not None
        else [0.0] * 6
    ) or [0.0] * 6
    rest_left = parse_rest_pose_env("LEFT_REST_POSE", left_fallback)
    rest_right = parse_rest_pose_env("RIGHT_REST_POSE", right_fallback)

    # Connect the teleop first (no motion happens on connect — just the WS
    # handshake + in-VR wrist calibration).
    print(f"Connecting VR teleop relay at {args.ws_url} ...")
    teleop = BiQuestTeleoperator(
        BiQuestTeleoperatorConfig(
            id="molmoact-vr-eval",
            ws_url=args.ws_url,
            connect_timeout_s=args.connect_timeout_s,
            rest_qpos_left=rest_left,
            rest_qpos_right=rest_right,
            **_ik_kwargs(args.ik),
        )
    )
    teleop.connect()
    _teleop = teleop
    print("VR teleop connected.")

    # Gate ALL arm motion behind an explicit operator confirmation on hardware.
    _confirm_hardware_motion(args.sim, args.require_confirm)
    _motion_armed = True  # from here on, _park_robot is allowed to move the arm

    teleop_period_s = 1.0 / max(1.0, float(args.teleop_freq_hz))

    # --- teleop-only sanity loop (no policy / cameras / recording) ---------
    if args.no_policy:
        move_to_start_position(env, bimanual, left_cfg, right_cfg)
        run_teleop_only(env, teleop, teleop_period_s)
        return

    # --- full policy + human-in-the-loop session --------------------------
    eval_cfg = left_cfg.get("eval") or {}
    mode = eval_cfg.get("mode", "server")
    if mode == "local":
        policy = MolmoActLocal(**(eval_cfg.get("local") or {}))
    elif mode == "server":
        policy = MolmoAct(
            server=eval_cfg.get("molmoact_server"),
            jpeg_quality=args.jpeg_quality if args.transport == "jpeg" else 0,
        )
    else:
        raise SystemExit(f"eval.mode must be 'server' or 'local', got {mode!r}")

    print("Right-B pauses the policy; hold grip to teleoperate; right-B resumes.")
    if viewer_publish:
        print("[view] publishing follower pose — run tools/viewer_client.py to watch.")
    if args.max_joint_step_rad:
        print(f"[safety] policy step clamp: +/-{args.max_joint_step_rad} rad per joint per step")
    print()

    # run_session_vr issues the first (post-confirmation) move at the start of
    # each rollout, so no separate pre-move here.
    run_session_vr(
        env=env,
        policy=policy,
        left_cfg=left_cfg,
        right_cfg=right_cfg,
        bimanual=bimanual,
        num_rollouts=args.num_episodes,
        teleop=teleop,
        teleop_period_s=teleop_period_s,
        max_joint_step_rad=args.max_joint_step_rad,
        viewer_publish=viewer_publish,
        episode_time_s=args.episode_time_s,
        count_human_time=args.count_human_time,
    )

    # See launch_molmoact_inference: threading._shutdown() joins i2rt's
    # non-daemon control thread before atexit runs, so cleanup must happen here
    # or the interpreter hangs until the operator hits Ctrl-C.
    _park_robot()


if __name__ == "__main__":
    main()
