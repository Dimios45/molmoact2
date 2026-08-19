"""MolmoAct2 closed-loop inference on the bimanual YAM — no human in the loop.

Autonomous policy rollouts with a live 3-camera view. You type the task
instruction at the start of each episode; ``Ctrl-C`` ends that episode and
returns you to the prompt for the next one, so a session is a sequence of
"instruct, watch, cut, re-instruct" cycles without restarting the process.

The loop **prefetches action chunks**: inference for chunk N+1 is issued while
chunk N is still executing, so the arm does not stall between chunks. The
prefetch is fired just-in-time (roughly one measured inference latency before
the current chunk runs out) rather than at chunk start, which keeps the
observation the policy reasons about as fresh as possible. Measured on this
rig: 0.22 s inference against 0.83 s of motion per chunk, i.e. ~78% duty
without prefetch and ~100% with it.

For the VR human-in-the-loop variant (pause, teleoperate, resume) use the
sibling ``launch_yaml_eval_molmoact_vr.py`` instead.

CLI::

    python examples/yam/launch_molmoact_inference.py \\
        --left_config_path examples/yam/configs/yam_left.yaml \\
        --right_config_path examples/yam/configs/yam_right.yaml \\
        --num-episodes 5 --episode-time-s 60 --transport jpeg
"""

from __future__ import annotations

import atexit
import logging
import os
import re
import sys
import threading
import time

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional

import numpy as np
import tyro

from eval_utils import (
    EvalRolloutSaver,
    LiveCameraView,
    RolloutOutcome,
    convert_session_subprocess,
    move_rollout,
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

from launch_yaml_eval_molmoact import _build_env

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# atexit parking (same pattern as the sibling launchers)
# ---------------------------------------------------------------------------

_env: Optional[RobotEnv] = None
_bimanual: bool = False
_left_cfg: Optional[Dict[str, Any]] = None
_right_cfg: Optional[Dict[str, Any]] = None
_cleanup_done: bool = False
_motion_armed: bool = False  # only True once motion has been authorized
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
    """atexit hook: park the arm(s) on any exit path.

    Does nothing unless motion was armed, so aborting at the confirmation
    prompt exits without ever commanding the arm.
    """
    global _cleanup_done
    if _cleanup_done or _env is None:
        return
    _cleanup_done = True
    if not _motion_armed:
        # Nothing was ever commanded, so do not move the arm now either — that
        # is the promise the GO gate makes. But building the robot energized the
        # motors and started i2rt's control thread, which is non-daemon: leaving
        # it running keeps the interpreter alive and the process only exits
        # after a stray Ctrl-C. De-energizing releases it and restores exactly
        # the state the arms were in before the run.
        print("No motion was armed — exiting without commanding the arm.")
        _power_off()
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
    # from the home pose: the operator gets a few seconds to intervene (or to
    # put a hand under them) before that happens.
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
    _power_off()


def _power_off() -> None:
    """Set motor torques to zero via the robot's ``close()``.

    After this the arms are not held: i2rt's ``MotorChainRobot.close`` stops the
    control thread and zeroes all torques. Only call it once the arms are at a
    pose you are happy for them to relax from.
    """
    print("Powering off (motor torques -> 0) ...")
    try:
        close = getattr(_env.robot() if _env is not None else None, "close", None)
        if close is None:
            print("  robot exposes no close(); arms remain energized.")
            return
        close()
        print("  arms de-energized.")
    except Exception as exc:  # noqa: BLE001 — best-effort cleanup
        logger.warning("Power-off failed: %s", exc)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@dataclass
class Args:
    left_config_path: str
    """Path to the left arm configuration YAML file."""

    right_config_path: Optional[str] = None
    """Path to the right arm configuration YAML file (for bimanual operation)."""

    num_episodes: Annotated[int, tyro.conf.arg(aliases=("-n",))] = 1
    """How many episodes to run in this session."""

    episode_time_s: float = 0.0
    """Wall-clock limit for a single episode, in seconds. 0 = no limit (run
    until Ctrl-C, a cv2 keypress, or the config's max_steps)."""

    transport: Literal["jpeg", "raw"] = "jpeg"
    """Wire format for camera frames. 'jpeg' (q95, ~35x smaller) measured
    0.22 s per inference on this Wi-Fi rig vs 0.51 s for 'raw'. Use 'raw' only
    to rule out compression as a variable, or against a server too old to
    decode encoded frames."""

    jpeg_quality: int = 95
    """JPEG quality when --transport jpeg. 95 costs ~10 ms over 75 and keeps
    more fidelity, so it is the default."""

    prefetch: bool = True
    """Overlap inference for the next chunk with execution of the current one.
    Disable to measure the stop-and-think baseline."""

    prefetch_margin_s: float = 0.15

    exec_steps_per_chunk: int = 0
    """Re-query the policy after this many actions instead of after the whole
    chunk (0 = whole chunk, the default).

    MEASURED HARMFUL on MolmoAct2-BimanualYAM -- leave this at 0. The idea was
    to close the loop tighter, but the checkpoint emits a temporally coherent
    30-step plan and expects all of it to run. Executing only the first N and
    re-planning makes the arm repeat the opening fragment of a reach and
    abandon it, so the part where the gripper arrives and closes never
    executes. Hardware A/B on the cloth-fold task, everything else identical:

        full 30-action chunks (n=11): path/net 15.5, net travel 6.43 rad
        --exec-steps-per-chunk 8      path/net 26.2, net travel 2.72 rad

    It also bought almost nothing it was meant to: over ethernet the
    observation age was 0.39 s with it versus 0.45 s without, because
    --adaptive-prefetch already covers that. Kept only so the experiment can be
    repeated on a checkpoint with a different action horizon."""

    adaptive_prefetch: bool = False
    """Time the prefetch trigger with the MEASURED step duration instead of
    1/hz. The nominal value is ~4x optimistic (see step_dt below), which makes
    the prefetch fire on the first step of every chunk, so the next chunk is
    planned from an observation a whole chunk old. Opt-in for the same reason."""

    """Safety margin added to the measured inference latency when deciding how
    early to fire the prefetch. Larger = more certain the next chunk is ready,
    at the cost of a slightly staler observation."""

    max_joint_step_rad: float = 0.3
    """SAFETY clamp: cap how far any single joint may be commanded from its
    current measured position in one step, so one bad action cannot lunge the
    arm. 0 disables."""

    sim: bool = False
    """Run against i2rt MuJoCo sim robots (no CAN, no hardware)."""

    require_confirm: bool = True
    """On hardware (not --sim), require typing GO before any arm motion."""

    live_view: bool = True
    """Show the 3-pane cv2 window (LEFT / FRONT / RIGHT) during rollouts."""

    swap_arms: bool = False
    """Send the 14-D state as [right, left] and unswap the returned chunk. Off
    by default: the mirroring it compensated for came from the CAN channels
    being assigned to the wrong arms, now fixed in the configs. Kept for A/B."""

    continue_on_error: bool = False
    """Keep going after an episode raises. Off by default: a robot/CAN fault
    means the next episode would drive a broken bus, so the session stops and
    tells you to check arm_health.py. Policy or network errors are recoverable
    and always roll on to the next episode regardless."""

    reset_between_episodes: bool = True
    """Ramp the arms to agent.start_joints (the home pose) before each episode.
    This is why the arms return home every episode: it gives every rollout the
    same initial condition, and it is a deliberate reset, not the safety clamp.
    Disable to start each episode from wherever the previous one ended."""

    power_off_on_exit: bool = False
    """On exit, ramp the arms to the home pose and then hold, offering a second
    Ctrl-C to de-energize (motor torques -> 0). Set False to leave the arms
    energized and holding home, which is how the launcher behaved before."""


# ---------------------------------------------------------------------------
# Prefetching inference
# ---------------------------------------------------------------------------


class ChunkPrefetcher:
    """Runs ``policy.inference`` on a worker thread so the next action chunk is
    ready the moment the current one runs out.

    Only ever one request is in flight: the server serializes ``predict_action``
    behind a lock, so a second concurrent call would queue rather than overlap
    (measured: 2 in flight gave +7% throughput, i.e. noise). The win here is
    hiding latency behind arm motion, not parallelism.

    Tracks an EMA of observed latency so callers can decide *when* to fire.
    """

    def __init__(self, policy: MolmoAct, initial_latency_s: float = 0.35) -> None:
        self._policy = policy
        self.latency_s = float(initial_latency_s)
        self._lock = threading.Lock()
        # A plain daemon thread, not a ThreadPoolExecutor: the executor's worker
        # threads are non-daemon, so the interpreter joins them at exit and a
        # Ctrl-C arriving during that join surfaces as a KeyboardInterrupt
        # traceback out of threading._shutdown. A daemon thread is simply
        # abandoned at exit, which is what we want for a discarded inference.
        self._thread: Optional[threading.Thread] = None
        self._result: Optional[List[Any]] = None
        self._error: Optional[BaseException] = None
        self.used_pending: bool = False

    @property
    def busy(self) -> bool:
        """True while a chunk is being computed *or* is computed but unconsumed.
        Guards against firing a second prefetch for the same chunk boundary."""
        return self._thread is not None

    def submit(self, obs: Dict[str, Any], instruction: str) -> None:
        """Kick off inference for the next chunk from ``obs``. No-op if a chunk
        is already in flight or waiting to be consumed."""
        if self._thread is not None:
            return
        input_dict = self._policy.prepare_input(obs, instruction)
        with self._lock:
            self._result = self._error = None

        def _run() -> None:
            t0 = time.perf_counter()
            try:
                actions = self._policy.inference(input_dict)["actions"]
            except BaseException as exc:  # noqa: BLE001 — re-raised in take()
                with self._lock:
                    self._error = exc
                return
            with self._lock:
                self._result = actions
                # 0.3 EMA: tracks a changing link quickly without letting one
                # slow call dominate the trigger point.
                self.latency_s = 0.3 * (time.perf_counter() - t0) + 0.7 * self.latency_s

        self._thread = threading.Thread(target=_run, name="molmoact-prefetch", daemon=True)
        self._thread.start()

    def take(self, obs: Dict[str, Any], instruction: str) -> List[Any]:
        """Return the next chunk, blocking only if the prefetch has not landed.
        Falls back to a synchronous inference when nothing was prefetched."""
        # Which path ran decides how stale the returned chunk's observation is,
        # and the caller reports that, so record it.
        self.used_pending = self._thread is not None
        if self._thread is None:
            self.submit(obs, instruction)
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        with self._lock:
            err, res = self._error, self._result
            self._result = self._error = None
        if err is not None:
            raise err
        if res is None:
            raise RuntimeError("prefetch returned no action chunk")
        return res

    def drop(self) -> None:
        """Abandon any in-flight or unconsumed chunk (the episode ended, so it
        is stale). The daemon thread is left to finish and be collected."""
        self._thread = None
        with self._lock:
            self._result = self._error = None

    def close(self) -> None:
        """Release state. Never blocks: the worker is a daemon thread."""
        self.drop()


# ---------------------------------------------------------------------------
# Motion
# ---------------------------------------------------------------------------


def _clamped_step(
    env: RobotEnv,
    target: np.ndarray,
    max_joint_step_rad: float,
    clamped: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Command ``target`` via sub-tick interpolation, after clamping it to
    within ``max_joint_step_rad`` of the current measured pose.

    Mirrors ``dynamic_smoothing`` from the base launcher, plus the safety
    clamp: a single outlier action can then only move the arm by the clamp, and
    the policy still converges over subsequent steps.
    """
    curr = env.get_robot_state()["joint_positions"]
    target = np.asarray(target, dtype=float)
    if max_joint_step_rad and max_joint_step_rad > 0.0:
        limited = np.clip(target, curr - max_joint_step_rad, curr + max_joint_step_rad)
        if not np.array_equal(limited, target):
            if clamped is not None:
                clamped[0] += 1
            else:
                logger.warning(
                    "[safety] policy target clamped to +/-%.2f rad/step (requested %.2f rad)",
                    max_joint_step_rad,
                    float(np.abs(curr - target).max()),
                )
        target = limited

    steps = min(int(float(np.abs(curr - target).max()) / 0.01), 100)
    if steps <= 1:
        env.step_command_only(target)
    else:
        for jnt in np.linspace(curr, target, steps):
            env.step_command_only(jnt)
            time.sleep(0.001)
    return env.get_obs()


def run_one_episode(
    env: RobotEnv,
    policy: MolmoAct,
    saver: EvalRolloutSaver,
    instruction: str,
    episode_idx: int,
    num_episodes: int,
    max_steps: int,
    live_view: LiveCameraView,
    args: Args,
    control_hz: float,
) -> RolloutOutcome:
    """Run one autonomous episode.

    Ends on: ``Ctrl-C`` (interrupt), ``--episode-time-s`` elapsed, ``max_steps``,
    or a cv2 keypress (``y`` success / ``n`` failure / ``q`` quit).

    With ``--prefetch`` the next chunk is requested once the remaining motion
    in the current chunk drops below the measured inference latency plus
    ``--prefetch-margin-s``, so execution and inference overlap.
    """
    chunk_len = max(1, int(policy.get_action_horizon()))
    if args.exec_steps_per_chunk > 0:
        chunk_len = min(chunk_len, args.exec_steps_per_chunk)
    dt = 1.0 / max(1.0, control_hz)
    # Nominal dt (1/hz) is about 4x optimistic on this rig: _clamped_step splits
    # every action into 0.01 rad sub-steps, one per control tick, so a single
    # action takes ~0.13 s in practice rather than 0.033 s. The prefetch trigger
    # below compares remaining motion against inference latency, so with the
    # nominal value it is satisfied on the very first step of a chunk and the
    # next chunk ends up planned from a whole-chunk-old observation.
    step_dt = dt
    prefetcher = ChunkPrefetcher(policy) if args.prefetch else None
    # Mutable so _clamped_step can tally without a global; a per-event warning
    # spammed the log once the policy started asking for large jumps.
    clamped = [0]
    pending_obs_t = time.perf_counter()
    chunk_obs_t = pending_obs_t
    deadline = time.perf_counter() + args.episode_time_s if args.episode_time_s > 0 else None

    step = 0
    try:
        # First chunk is always synchronous: nothing to overlap with yet.
        obs_t = time.perf_counter()
        chunk = policy.inference(policy.prepare_input(env.get_obs(), instruction))["actions"]
        chunk_obs_t = obs_t
        log_chunk(policy, step, max_steps, deadline, args.episode_time_s, clamped,
                  extra=f"  obs {time.perf_counter() - chunk_obs_t:4.1f}s old")

        while step < max_steps:
            n = min(chunk_len, len(chunk))
            for i in range(n):
                if deadline is not None and time.perf_counter() >= deadline:
                    return RolloutOutcome(end_reason="timeout", last_step=step)

                # Just-in-time prefetch: fire when the motion still queued in
                # this chunk is about to run out. Firing at chunk start instead
                # would work too, but the policy would then be reasoning about
                # an observation a whole chunk old.
                if prefetcher is not None and not prefetcher.busy:
                    eff_dt = step_dt if args.adaptive_prefetch else dt
                    remaining_s = (n - i) * eff_dt
                    if remaining_s <= prefetcher.latency_s + args.prefetch_margin_s:
                        pending_obs_t = time.perf_counter()
                        prefetcher.submit(env.get_obs(), instruction)

                step_t0 = time.perf_counter()
                obs_pre = env.get_obs()
                obs_post = _clamped_step(
                    env, np.asarray(chunk[i]), args.max_joint_step_rad, clamped
                )
                # EMA of how long an action really takes, for the trigger above.
                step_dt = 0.2 * (time.perf_counter() - step_t0) + 0.8 * step_dt
                saver.add_step(obs_pre=obs_pre, obs_post=obs_post or obs_pre, source="policy")
                step += 1

                key = live_view.update(
                    obs=obs_pre,
                    rollout_idx=episode_idx,
                    num_rollouts=num_episodes,
                    step=step,
                    max_steps=max_steps,
                    instruction=instruction,
                )
                if key in ("y", "n", "q"):
                    return RolloutOutcome(
                        end_reason={"y": "success", "n": "failure", "q": "quit"}[key],
                        last_step=step,
                    )
                if step >= max_steps:
                    break

            if prefetcher is not None:
                fallback_obs_t = time.perf_counter()
                chunk = prefetcher.take(env.get_obs(), instruction)
                # take() falls back to a fresh synchronous call if nothing was
                # in flight, so the age depends on which path ran.
                chunk_obs_t = pending_obs_t if prefetcher.used_pending else fallback_obs_t
            else:
                chunk_obs_t = time.perf_counter()
                chunk = policy.inference(policy.prepare_input(env.get_obs(), instruction))["actions"]
            log_chunk(policy, step, max_steps, deadline, args.episode_time_s, clamped,
                      extra=f"  obs {time.perf_counter() - chunk_obs_t:4.1f}s old")

        return RolloutOutcome(end_reason="timeout", last_step=step)
    except KeyboardInterrupt:
        # Ctrl-C ends THIS episode only; the session loop prompts for the next.
        print("\n[episode] Ctrl-C — ending this episode.")
        return RolloutOutcome(end_reason="quit", last_step=step)
    finally:
        if prefetcher is not None:
            prefetcher.close()


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------


def _prompt_instruction(episode_idx: int, num_episodes: int, last: str) -> Optional[str]:
    """Ask for this episode's instruction. Returns ``None`` to end the session
    (the operator typed ``q``/``quit`` or hit Ctrl-C/EOF at the prompt)."""
    suffix = f" (Enter reuses '{last}', q quits)" if last else " (q quits)"
    try:
        text = input(f"\n[episode {episode_idx + 1}/{num_episodes}] Task instruction{suffix}: ")
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    text = text.strip()
    if text.lower() in ("q", "quit", "exit"):
        return None
    return text or last


def run_session(
    env: RobotEnv,
    policy: MolmoAct,
    left_cfg: Dict[str, Any],
    right_cfg: Optional[Dict[str, Any]],
    bimanual: bool,
    args: Args,
) -> None:
    """Run episodes until ``--num-episodes`` is reached or the operator quits at
    the instruction prompt, then convert the labeled set to LeRobot."""
    storage = left_cfg["storage"]
    base_save_dir = Path(storage["base_dir"]) / "data" / storage["task_directory"]
    max_steps = int(left_cfg.get("max_steps", 1000))
    control_hz = float(left_cfg.get("hz", 30))
    last_prompt = storage.get("language_instruction") or ""

    eval_cfg = left_cfg.get("eval") or {}
    cam_srv_cfg = eval_cfg.get("camera_server") or {}
    # pub_endpoint is deliberately NOT passed. Supplying it puts LiveCameraView
    # in "thread" mode, which drives cv2 from a daemon thread — and this
    # OpenCV is built against Qt5, whose GUI must live on the main thread. In
    # thread mode namedWindow/imshow deadlock inside the daemon thread: no
    # error, no window, and the rollout runs on blind. Verified directly:
    # main thread -> WND_PROP_VISIBLE=1.0, daemon thread -> hangs forever.
    #
    # Thread mode existed to keep the window repainting while the loop sat
    # inside a multi-second policy.inference(). Prefetching removes that
    # stall (inference overlaps arm motion), so obs mode on the main thread
    # both works and repaints often enough.
    live_view = LiveCameraView(
        enabled=bool(eval_cfg.get("live_view_enabled", True)) and args.live_view and _display_available(),
        pub_endpoint=None,
        recv_timeout_ms=int(cam_srv_cfg.get("recv_timeout_ms", 100)),
    )

    if not _display_available():
        print("[view] No display detected (DISPLAY unset) — running headless, no cv2 window.\n"
              "       Label episodes at the stdin prompt instead of with y/n/q.\n"
              "       For the live view, run from a desktop terminal or: export DISPLAY=:1")

    session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    labeled: List[Path] = []

    try:
        for episode_idx in range(args.num_episodes):
            if args.reset_between_episodes:
                move_to_start_position(env, bimanual, left_cfg, right_cfg)
            else:
                print("[session] --no-reset-between-episodes: starting from the current pose.")

            instruction = _prompt_instruction(episode_idx, args.num_episodes, last_prompt)
            if instruction is None:
                print("[session] Ending session at operator request.")
                break
            last_prompt = instruction

            rollout_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            rollout_dir = base_save_dir / "eval" / rollout_timestamp
            saver = EvalRolloutSaver(
                rollout_dir=rollout_dir,
                instruction=instruction,
                max_workers=int(storage.get("saver_max_workers", 2)),
                png_compress_level=int(storage.get("png_compress_level", 1)),
            )

            limit = f"{args.episode_time_s:.0f}s" if args.episode_time_s > 0 else "no time limit"
            print(f"\n--- Episode {episode_idx + 1}/{args.num_episodes} ({limit}) ---")
            print(f"  instruction: {instruction}")
            print(f"  rollout_dir: {rollout_dir}")
            print("  Ctrl-C ends this episode; y/n/q in the cv2 window labels it.")

            episode_t0 = time.perf_counter()
            try:
                outcome = run_one_episode(
                    env=env,
                    policy=policy,
                    saver=saver,
                    instruction=instruction,
                    episode_idx=episode_idx,
                    num_episodes=args.num_episodes,
                    max_steps=max_steps,
                    live_view=live_view,
                    args=args,
                    control_hz=control_hz,
                )
            except Exception as exc:  # noqa: BLE001
                # A failed inference (server down, bad chunk) must not lose the
                # frames already recorded, nor kill the remaining episodes: the
                # arm stops where it is and we move on to the next prompt.
                # Flush first: a CAN or motor fault used to kill the process
                # outright and take the whole trajectory with it, leaving only
                # the PNGs. The h5 is written before anything else is decided.
                saver.flush()
                saver.write_err(reason=repr(exc), step=saver.num_steps)
                logger.exception("Episode %d failed: %s", episode_idx + 1, exc)
                # Say which it was: a partial trajectory is worth keeping, an
                # empty one only has err.md and should not read as "saved".
                if saver.num_steps:
                    print(f"  -> episode FAILED after {saver.num_steps} steps; "
                          "partial rollout saved")
                else:
                    print("  -> episode FAILED before any step was recorded; "
                          "only err.md written")
                print(f"     {rollout_dir}")
                if is_hardware_fault(exc) and not args.continue_on_error:
                    print(
                        "\n  This looks like a robot/CAN fault, so the session stops here"
                        " rather than\n  starting another episode into a broken bus."
                        " Check the arms with:\n"
                        "      examples/yam/.venv/bin/python examples/yam/run/arm_health.py\n"
                        "  Override with --continue-on-error."
                    )
                    break
                continue

            saver.flush()
            wall_s = time.perf_counter() - episode_t0
            rate = outcome.last_step / wall_s if wall_s > 0 else 0.0
            print(
                f"  ended: {outcome.end_reason}  |  {outcome.last_step} steps in "
                f"{format_duration(wall_s)} ({rate:.1f} steps/s)"
            )
            label = resolve_label(outcome)
            if label is not None:
                # Print move_rollout's return value, not a reconstruction of it:
                # the real destination nests under a date directory.
                new_path = move_rollout(rollout_dir, label, base_save_dir)
                labeled.append(new_path)
                print(f"  -> labeled '{label}': {new_path}")
            else:
                print(f"  -> kept in eval/: {rollout_dir}")
    except KeyboardInterrupt:
        # Ctrl-C outside an episode (e.g. during the reset move) ends the
        # session cleanly rather than unwinding with a traceback.
        print("\n[session] Interrupted — ending session.")
    finally:
        live_view.close()
        # Park first, convert second. Conversion is minutes of ffmpeg; the arms
        # should not be holding the last policy pose for all of it.
        _park_now()
        _convert_if_any(labeled, base_save_dir, session_timestamp, left_cfg)


def _convert_if_any(
    labeled: List[Path], base_save_dir: Path, session_timestamp: str, left_cfg: Dict[str, Any]
) -> None:
    """Best-effort LeRobot conversion of this session's labeled rollouts.

    Runs out of process in examples/yam/.venv-lerobot — see
    convert_session_subprocess for why it cannot happen in this interpreter.
    """
    if not labeled:
        print("\n[session] No labeled rollouts — nothing to convert.")
        return

    output_dir = base_save_dir / "eval_lerobot_v30" / session_timestamp
    result = convert_session_subprocess(
        session_rollout_dirs=labeled,
        output_dir=output_dir,
        # The converter reads fps/vcodec/action_mode from the same config the
        # session ran with, so its defaults can't drift from this launcher's.
        config_path=Path(left_cfg["_config_path"]) if left_cfg.get("_config_path") else None,
    )
    if result is not None:
        print(f"[session] LeRobot v3.0 dataset: {result}")


def _confirm_hardware_motion(sim: bool, require_confirm: bool) -> None:
    """Block until motion on real hardware is explicitly authorized."""
    if sim or not require_confirm:
        return
    print("\n" + "=" * 66)
    print(" HARDWARE MODE — the arms are about to MOVE: first to the home")
    print(" pose, then under autonomous policy control with NO human in the")
    print(" loop. Clear the workspace and keep a hand on the e-stop.")
    print("")
    print(" This is NOT the task prompt. You are asked for the task instruction")
    print(" AFTER the arms have moved to home.")
    print("=" * 66)
    try:
        resp = input(" Type GO (capitals) then Enter to allow motion, anything else aborts: ").strip()
    except EOFError:
        resp = ""
    if resp != "GO":
        raise SystemExit("Aborted before any motion (no 'GO').")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    atexit.register(_park_robot)

    args = tyro.cli(Args)
    if args.num_episodes < 1:
        raise SystemExit("--num-episodes must be >= 1")

    env, left_cfg, right_cfg, bimanual = _build_env(args)

    global _env, _bimanual, _left_cfg, _right_cfg, _motion_armed, _power_off_on_exit
    _env, _bimanual, _left_cfg, _right_cfg = env, bimanual, left_cfg, right_cfg
    _power_off_on_exit = args.power_off_on_exit

    storage = left_cfg["storage"]
    log_path = start_session_log(Path(storage["base_dir"]) / "data" / storage["task_directory"])

    print("=" * 72)
    print(f"Robot mode : {'SIM (i2rt MuJoCo — no hardware)' if args.sim else 'HARDWARE'}")
    print(f"Robot      : {env.robot().__class__.__name__}")
    print(f"Control    : {left_cfg.get('hz', 30)} Hz, max_steps={left_cfg.get('max_steps', 1000)}")
    print(f"Episodes   : {args.num_episodes}, per-episode limit: "
          f"{args.episode_time_s or 'none'}")
    print(f"Transport  : {args.transport}"
          + (f" q{args.jpeg_quality}" if args.transport == "jpeg" else "")
          + f", prefetch={args.prefetch}")
    if args.max_joint_step_rad:
        print(f"Safety     : clamp +/-{args.max_joint_step_rad} rad per joint per step")
    if log_path:
        print(f"Session log: {log_path}")
    print("=" * 72)

    eval_cfg = left_cfg.get("eval") or {}
    mode = eval_cfg.get("mode", "server")
    if mode == "local":
        policy = MolmoActLocal(**(eval_cfg.get("local") or {}))
    elif mode == "server":
        policy = MolmoAct(
            server=eval_cfg.get("molmoact_server"),
            jpeg_quality=args.jpeg_quality if args.transport == "jpeg" else 0,
            swap_arms=args.swap_arms,
        )
    else:
        raise SystemExit(f"eval.mode must be 'server' or 'local', got {mode!r}")

    _confirm_hardware_motion(args.sim, args.require_confirm)
    _motion_armed = True

    run_session(env, policy, left_cfg, right_cfg, bimanual, args)

    # Park and de-energize HERE rather than leaving it to the atexit hook.
    # CPython runs threading._shutdown() -- which joins every non-daemon thread
    # -- BEFORE atexit handlers. i2rt's control thread is non-daemon and only
    # stops inside close(), so deferring cleanup to atexit deadlocked the
    # interpreter on a thread that only the pending cleanup could stop, and the
    # session always needed a Ctrl-C to finish. _park_robot is idempotent via
    # _cleanup_done, so the atexit registration still covers abnormal exits.
    _park_robot()


if __name__ == "__main__":
    main()
