"""Diagnostic: print the Quest controllers' button arrays from the relay.

Passive WS listener on the relay's /ws. For each xr_frame it prints, per hand,
the length of the buttons array and which indices are currently pressed. Use it
to find the real index of the B / Y button on THIS headset+browser (the teleop
expects grip=1, A/X=4, B/Y=5).

    # relay must be running; Quest in VR streaming poses
    /home/yambox/vr-teleop-kit/.venv/bin/python examples/yam/run/button_probe.py

Then press each button in turn and watch which index lights up.
"""
import asyncio
import json
import websockets

URL = "ws://127.0.0.1:8443/ws"


async def main() -> None:
    print(f"connecting to {URL} ... press buttons on the controllers; Ctrl-C to stop")
    async with websockets.connect(URL, max_size=None) as ws:
        last = None
        async for raw in ws:
            try:
                msg = json.loads(raw)
            except Exception:
                continue
            if msg.get("type") != "xr_frame":
                continue
            ctrls = msg.get("controllers") or {}
            line = []
            for hand in ("left", "right"):
                c = ctrls.get(hand) or {}
                btns = c.get("buttons") or []
                pressed = [i for i, b in enumerate(btns) if b and b.get("p")]
                line.append(f"{hand}: n={len(btns)} pressed={pressed}")
            out = " | ".join(line)
            if out != last:  # only print on change so it's readable
                print(out, flush=True)
                last = out


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nstopped")
