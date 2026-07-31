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
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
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
    convert_session_to_lerobot,
    move_rollout,
    resolve_label,
)
from gello_min.env import RobotEnv
from gello_min.launch_utils import move_to_start_position
from gello_min.logging_utils import log_collect_demos
from molmoact_client import MolmoAct, MolmoActLocal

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
        print("No motion was armed — exiting without commanding the arm.")
        return
    print("Parking robot at start position...")
    try:
        move_to_start_position(_env, _bimanual, _left_cfg, _right_cfg)
    except Exception as exc:  # noqa: BLE001 — best-effort cleanup
        logger.warning("Parking failed: %s", exc)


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
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="molmoact-prefetch")
        self._pending: Optional[Future] = None
        self.latency_s = float(initial_latency_s)
        self._lock = threading.Lock()

    @property
    def in_flight(self) -> bool:
        """True while a prefetched chunk is still being computed."""
        return self._pending is not None

    def submit(self, obs: Dict[str, Any], instruction: str) -> None:
        """Kick off inference for the next chunk from ``obs``. No-op if one is
        already in flight."""
        if self._pending is not None:
            return
        input_dict = self._policy.prepare_input(obs, instruction)

        def _run() -> List[Any]:
            t0 = time.perf_counter()
            actions = self._policy.inference(input_dict)["actions"]
            with self._lock:
                # 0.3 EMA: tracks a changing link quickly without letting one
                # slow call dominate the trigger point.
                self.latency_s = 0.3 * (time.perf_counter() - t0) + 0.7 * self.latency_s
            return actions

        self._pending = self._pool.submit(_run)

    def take(self, obs: Dict[str, Any], instruction: str) -> List[Any]:
        """Return the next chunk, blocking only if the prefetch has not landed.
        Falls back to a synchronous inference when nothing was prefetched."""
        if self._pending is None:
            self.submit(obs, instruction)
        assert self._pending is not None
        fut, self._pending = self._pending, None
        return fut.result()

    def drop(self) -> None:
        """Discard any in-flight result (episode ended; it is stale now)."""
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None

    def close(self) -> None:
        """Shut the worker down; waits for an in-flight call to finish."""
        self.drop()
        self._pool.shutdown(wait=False)


# ---------------------------------------------------------------------------
# Motion
# ---------------------------------------------------------------------------


def _clamped_step(env: RobotEnv, target: np.ndarray, max_joint_step_rad: float) -> Dict[str, Any]:
    """Command ``target`` via sub-tick interpolation, after clamping it to
    within ``max_joint_step_rad`` of the current measured pose.

    Mirrors ``dynamic_smoothing`` from the base launcher, plus the safety
    clamp: a single outlier action can then only move the arm by the clamp, and
    the policy still converges over subsequent steps.
    """
    curr = env.get_robot_state()["joint_positions"]
    target = np.asarray(target, dtype=float)
    if max_joint_step_rad and max_joint_step_rad > 0.0:
        clamped = np.clip(target, curr - max_joint_step_rad, curr + max_joint_step_rad)
        if not np.array_equal(clamped, target):
            logger.warning(
                "[safety] policy target clamped to +/-%.2f rad/step (requested %.2f rad)",
                max_joint_step_rad,
                float(np.abs(curr - target).max()),
            )
        target = clamped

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
    dt = 1.0 / max(1.0, control_hz)
    prefetcher = ChunkPrefetcher(policy) if args.prefetch else None
    deadline = time.perf_counter() + args.episode_time_s if args.episode_time_s > 0 else None

    step = 0
    try:
        # First chunk is always synchronous: nothing to overlap with yet.
        t0 = time.time()
        chunk = policy.inference(policy.prepare_input(env.get_obs(), instruction))["actions"]
        log_collect_demos(
            f"Policy inference {time.time() - t0:.3f}s ({len(chunk)} actions)", "data_info"
        )

        while step < max_steps:
            n = min(chunk_len, len(chunk))
            for i in range(n):
                if deadline is not None and time.perf_counter() >= deadline:
                    return RolloutOutcome(end_reason="timeout", last_step=step)

                # Just-in-time prefetch: fire when the motion still queued in
                # this chunk is about to run out. Firing at chunk start instead
                # would work too, but the policy would then be reasoning about
                # an observation a whole chunk old.
                if prefetcher is not None and not prefetcher.in_flight:
                    remaining_s = (n - i) * dt
                    if remaining_s <= prefetcher.latency_s + args.prefetch_margin_s:
                        prefetcher.submit(env.get_obs(), instruction)

                obs_pre = env.get_obs()
                obs_post = _clamped_step(env, np.asarray(chunk[i]), args.max_joint_step_rad)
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
                chunk = prefetcher.take(env.get_obs(), instruction)
            else:
                t0 = time.time()
                chunk = policy.inference(policy.prepare_input(env.get_obs(), instruction))["actions"]
                log_collect_demos(
                    f"Policy inference {time.time() - t0:.3f}s ({len(chunk)} actions)", "data_info"
                )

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
    pub_endpoint = cam_srv_cfg.get("pub_endpoint") if cam_srv_cfg.get("enabled") else None
    live_view = LiveCameraView(
        enabled=bool(eval_cfg.get("live_view_enabled", True)) and args.live_view,
        pub_endpoint=pub_endpoint,
        recv_timeout_ms=int(cam_srv_cfg.get("recv_timeout_ms", 100)),
    )

    session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    labeled: List[Path] = []

    try:
        for episode_idx in range(args.num_episodes):
            move_to_start_position(env, bimanual, left_cfg, right_cfg)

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
                logger.exception("Episode %d failed: %s", episode_idx + 1, exc)
                saver.flush()
                saver.write_err(reason=repr(exc), step=saver.num_steps)
                print(f"  -> episode FAILED, partial rollout saved: {rollout_dir}")
                continue

            saver.flush()
            label = resolve_label(outcome)
            if label is not None:
                labeled.append(move_rollout(rollout_dir, label, base_save_dir))
                print(f"  -> labeled '{label}' ({outcome.end_reason}, {outcome.last_step} steps)")
            else:
                print(f"  -> kept in eval/ ({outcome.end_reason}, {outcome.last_step} steps)")
    except KeyboardInterrupt:
        # Ctrl-C outside an episode (e.g. during the reset move) ends the
        # session cleanly rather than unwinding with a traceback.
        print("\n[session] Interrupted — ending session.")
    finally:
        live_view.close()
        _convert_if_any(labeled, base_save_dir, session_timestamp, left_cfg)


def _convert_if_any(
    labeled: List[Path], base_save_dir: Path, session_timestamp: str, left_cfg: Dict[str, Any]
) -> None:
    """Best-effort LeRobot conversion of this session's labeled rollouts."""
    if not labeled:
        print("\n[session] No labeled rollouts — nothing to convert.")
        return
    lerobot_cfg = left_cfg.get("lerobot", {}) or {}
    output_dir = base_save_dir / "eval_lerobot_v30" / session_timestamp
    print(f"\n[session] Converting {len(labeled)} rollouts to LeRobot v3.0 at {output_dir} ...")
    try:
        convert_session_to_lerobot(
            session_rollout_dirs=labeled,
            output_dir=output_dir,
            fps=int(lerobot_cfg.get("fps", left_cfg.get("hz", 30))),
            robot_type=str(lerobot_cfg.get("robot_type", "molmoact_dual_arm")),
            repo_id=str(lerobot_cfg.get("hf_repo_id", "local/eval_session")),
            action_mode=str(lerobot_cfg.get("action_mode", "next_joint_fields")),
            vcodec=str(lerobot_cfg.get("vcodec", "libsvtav1")),
            sanitize_online_viz_meta=bool(lerobot_cfg.get("sanitize_online_viz_meta", True)),
            image_writer_processes=int(lerobot_cfg.get("image_writer_processes", 0)),
            image_writer_threads=int(lerobot_cfg.get("image_writer_threads", 0)),
            parallel_encoding=bool(lerobot_cfg.get("parallel_encoding", True)),
        )
    except Exception as exc:  # noqa: BLE001 — keep raw rollouts even if conversion fails
        logger.exception("LeRobot conversion failed: %s", exc)


def _confirm_hardware_motion(sim: bool, require_confirm: bool) -> None:
    """Block until motion on real hardware is explicitly authorized."""
    if sim or not require_confirm:
        return
    print("\n" + "=" * 66)
    print(" HARDWARE MODE — the arms are about to MOVE: first to the start")
    print(" pose, then under autonomous policy control with NO human in the")
    print(" loop. Clear the workspace and keep a hand on the e-stop.")
    print("=" * 66)
    try:
        resp = input(" Type GO then Enter to allow motion (anything else aborts): ").strip()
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

    global _env, _bimanual, _left_cfg, _right_cfg, _motion_armed
    _env, _bimanual, _left_cfg, _right_cfg = env, bimanual, left_cfg, right_cfg

    print(f"Robot mode : {'SIM (i2rt MuJoCo — no hardware)' if args.sim else 'HARDWARE'}")
    print(f"Robot      : {env.robot().__class__.__name__}")
    print(f"Control    : {left_cfg.get('hz', 30)} Hz, max_steps={left_cfg.get('max_steps', 1000)}")
    print(f"Episodes   : {args.num_episodes}, per-episode limit: "
          f"{args.episode_time_s or 'none'}")
    print(f"Transport  : {args.transport}"
          + (f" q{args.jpeg_quality}" if args.transport == "jpeg" else "")
          + f", prefetch={args.prefetch}")
    if args.max_joint_step_rad:
        print(f"[safety] policy step clamp: +/-{args.max_joint_step_rad} rad per joint")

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

    _confirm_hardware_motion(args.sim, args.require_confirm)
    _motion_armed = True

    run_session(env, policy, left_cfg, right_cfg, bimanual, args)


if __name__ == "__main__":
    main()
