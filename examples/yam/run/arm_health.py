"""Report per-motor error codes and temperatures for both YAM arms.

Answers "why is one arm blinking red" with the motor's own fault code instead of
guessing from the LED. A red blink can mean over-current, over-temperature,
overload or simply disabled, and those call for very different responses.

Reads only. It never commands a position, so it is safe to run while the arms
are holding. It does open the CAN interfaces, so stop the eval first: i2rt does
not share a bus between two processes.

    examples/yam/.venv/bin/python examples/yam/run/arm_health.py
    examples/yam/.venv/bin/python examples/yam/run/arm_health.py --watch
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from omegaconf import OmegaConf  # noqa: E402

from i2rt.motor_drivers.utils import MotorErrorCode  # noqa: E402

CFG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs")
# Anything other than "normal" is worth surfacing loudly.
OK = MotorErrorCode.normal


def _code(raw) -> int:
    """MotorInfo.error_code is an int here but a hex string elsewhere in i2rt."""
    if isinstance(raw, str):
        return int(raw, 16)
    return int(raw)


def _describe(raw) -> str:
    """Decode a motor error code into i2rt's human-readable name."""
    try:
        return MotorErrorCode.motor_error_code_dict.get(_code(raw), f"unknown({raw})")
    except (TypeError, ValueError):
        return f"unparsable({raw!r})"


def _report(name: str, robot) -> bool:
    """Print one arm's per-motor state. Returns True if every motor is normal."""
    states = robot.motor_chain.read_states()
    healthy = True
    print(f"\n  {name} arm ({len(states)} motors)")
    print(f"    {'joint':<8}{'error':<26}{'pos (rad)':>11}{'amps':>8}{'mos °C':>9}{'rotor °C':>10}")
    for i, st in enumerate(states):
        ok = _code(st.error_code) == OK
        healthy &= ok
        print(
            f"    {'j' + str(i + 1):<8}{_describe(st.error_code):<26}{st.pos:>11.3f}"
            f"{st.eff:>8.2f}{st.temp_mos:>9.0f}{st.temp_rotor:>10.0f}"
            f"{'' if ok else '   <-- FAULT'}"
        )
    return healthy


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true", help="re-read every 2 s until Ctrl-C")
    args = ap.parse_args()

    robots = {}
    for side in ("left", "right"):
        cfg = OmegaConf.to_container(
            OmegaConf.load(os.path.join(CFG_DIR, f"yam_{side}.yaml")), resolve=True
        )
        from gello_min.launch_utils import instantiate_from_dict

        robots[side] = instantiate_from_dict(cfg["robot"]).robot

    try:
        while True:
            print("=" * 74)
            allgood = all(_report(side, r) for side, r in robots.items())
            print(
                "\n  "
                + ("all motors normal" if allgood else "at least one motor is FAULTED (see above)")
            )
            if not args.watch:
                return 0 if allgood else 1
            time.sleep(2.0)
    except KeyboardInterrupt:
        return 0
    except Exception:
        # Print before the hard exit below, which would otherwise swallow it.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(2)
    finally:
        # Leave the arms exactly as found: energized and holding. Closing here
        # would zero the torques and drop them. os._exit because i2rt's control
        # thread is non-daemon and only stops in close().
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
