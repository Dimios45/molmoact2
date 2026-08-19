"""Terminal and file logging shared by the MolmoAct2 YAM launchers.

Both `launch_molmoact_inference.py` (autonomous) and
`launch_yaml_eval_molmoact_vr.py` (human-in-the-loop) want the same three
things, so they live here rather than being copied into each:

* a readable one-line-per-chunk progress readout instead of the client's
  per-call debug spew (`MOLMOACT_VERBOSE=1` brings the spew back),
* a persistent copy of the session's terminal output, written next to the
  rollouts, so a run that ends in a crash or a forced power-off can still be
  diagnosed afterwards,
* a way to tell a robot/CAN fault apart from a policy or network error, because
  the two want opposite responses: stop and check the arms, versus retry.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional


# --------------------------------------------------------------------------
# Persistent session log
# --------------------------------------------------------------------------
class _Tee:
    """Duplicate a stream to a file, keeping the original a tty.

    Deliberately not shell ``tee``: piping a launcher's stdout would make it a
    pipe rather than a terminal, and the instruction prompt and the HITL
    launcher's cbreak keypress both depend on a real tty.
    """

    def __init__(self, stream: Any, sink: Any) -> None:
        self._stream, self._sink = stream, sink

    def write(self, data: str) -> int:
        self._stream.write(data)
        # Flush both: the sink so a power cut cannot lose the tail, and the
        # terminal because the LeRobot conversion subprocess writes straight to
        # fd 1. Without this, a launcher whose stdout is redirected to a file
        # block-buffers its own prints and they land after the subprocess's.
        self._stream.flush()
        self._sink.write(data)
        self._sink.flush()
        return len(data)

    def flush(self) -> None:
        self._stream.flush()
        self._sink.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()

    def fileno(self) -> int:
        return self._stream.fileno()


def start_session_log(base_dir: Path, tag: str = "session") -> Optional[Path]:
    """Mirror stdout and stderr into a timestamped file under ``base_dir/logs``.

    A session that died used to be undiagnosable: the run scripts logged the
    helper processes to /tmp, which a reboot wipes, and the launcher's own
    traceback only ever existed in the terminal scrollback. Writing beside the
    rollouts means the next "it crashed, what happened?" has an answer.
    """
    try:
        log_dir = base_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / f"{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        sink = open(path, "a", buffering=1)
        sys.stdout = _Tee(sys.stdout, sink)
        sys.stderr = _Tee(sys.stderr, sink)
        return path
    except OSError as exc:  # noqa: BLE001 — logging must never block a session
        print(f"[log] could not open a session log: {exc}")
        return None


# --------------------------------------------------------------------------
# Hardware fault classification
# --------------------------------------------------------------------------
# Substrings that mark a fault in the robot/CAN layer rather than in the policy
# or the network. A motor that stops answering raises from deep inside i2rt
# after its CAN retries are exhausted, and starting another episode just drives
# a broken bus -- so these stop the session, while a bad server response or a
# dropped connection is retried on the next episode.
_HARDWARE_FAULT_MARKERS = (
    "motor",
    "can0",
    "can1",
    "dmchain",
    "dm4310",
    "dm4340",
    "file descriptor",
    "motorchain",
    "socketcan",
)


def is_hardware_fault(exc: BaseException) -> bool:
    """Best-effort: does this exception come from the arm rather than the policy?"""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _HARDWARE_FAULT_MARKERS)


# --------------------------------------------------------------------------
# Progress readout
# --------------------------------------------------------------------------
def log_chunk(
    policy: Any,
    step: int,
    max_steps: int,
    deadline: Optional[float],
    budget_s: float,
    clamped: Optional[List[int]] = None,
    prefix: str = "  ",
    extra: str = "",
) -> None:
    """One line per action chunk: progress, latency split, and clamp activity.

    Reads ``policy.last_latency``, which the client fills in per call, so the
    client itself stays quiet. Chunks arrive every couple of seconds, which is
    a comfortable rate for a human to read; the per-step detail underneath is
    only ever interesting after the fact, and that is what the h5 is for.
    """
    lat = getattr(policy, "last_latency", None) or {}
    if deadline is not None and budget_s > 0:
        left = f"{max(0.0, deadline - time.perf_counter()):5.0f}s left"
    else:
        left = f"{step:5d} steps"
    rtt = lat.get("round_trip_s", 0.0)
    gpu = lat.get("gpu_s", 0.0)
    net = lat.get("transport_s", 0.0)
    clamp = f"  clamped x{clamped[0]}" if clamped and clamped[0] else ""
    print(
        f"{prefix}[{left}] step {step:>5}/{max_steps}  chunk {lat.get('n_actions', 0):>2}  "
        f"rtt {rtt:.2f}s (gpu {gpu:.2f} net {net:.2f})  "
        f"{lat.get('payload_mb', 0.0):.2f}MB{clamp}{extra}",
        flush=True,
    )


def format_duration(seconds: float) -> str:
    """``m:ss`` for episode summaries; hours never come up in a rollout."""
    seconds = max(0.0, float(seconds))
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"
