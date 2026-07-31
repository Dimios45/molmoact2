"""Diagnose MolmoAct2 /act latency from the NUC: GPU compute vs transport.

The server reports ``dt_ms`` (pure inference time). Comparing it against the
client's wall-clock splits the budget:

    wall = serialize + upload + dt_ms(GPU) + download + parse

so ``wall - dt_ms`` is everything that is NOT the model. On a Wi-Fi link with a
2.8 MB base64 payload that overhead can dominate, in which case the fix is the
transport (Ethernet, keep-alive, compressed images), not the model.

Modes:
  --sweep N,N     vary num_steps (probes the flow-matching denoiser cost)
  --scale F,F     vary image scale (probes payload/transport cost), 1.0 = 360x640
  --no-keepalive  fresh TCP connection per call (the current client's behavior)

    examples/yam/.venv/bin/python examples/yam/run/bench_server.py \
        --server 192.168.0.172:8202 --reps 8
"""

import argparse
import statistics
import time

import json_numpy
import numpy as np
import requests

json_numpy.patch()


def _summarize(label, walls, dts, nbytes):
    """Print one row: wall clock, server compute, and the transport remainder."""
    wall = statistics.median(walls)
    gpu = statistics.median(dts) / 1000.0 if dts else float("nan")
    overhead = wall - gpu
    jit = max(walls) - min(walls)
    print(
        f"{label:<26} wall={wall:5.3f}s  gpu={gpu:5.3f}s  "
        f"transport={overhead:5.3f}s  jitter={jit:5.3f}s  payload={nbytes/1e6:4.2f}MB"
    )
    return wall, gpu, overhead


def _call(sess, url, payload, timeout):
    """POST one payload; return (wall_seconds, server_dt_ms, request_bytes)."""
    body = json_numpy.dumps(payload)
    t0 = time.perf_counter()
    r = (sess or requests).post(
        url, data=body, timeout=timeout, headers={"Content-Type": "application/json"}
    )
    wall = time.perf_counter() - t0
    r.raise_for_status()
    out = json_numpy.loads(r.text)
    return wall, float(out.get("dt_ms", 0.0)), len(body)


def _synth_frame(h, w):
    """A smooth gradient + blocks frame. Compresses like a real scene, unlike
    random noise (which JPEG cannot shrink and would understate the win)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (yy / max(h - 1, 1) * 140 + xx / max(w - 1, 1) * 90)
    img = np.stack([base, base * 0.7 + 40, 200 - base * 0.5], axis=-1)
    img[h // 4 : h // 2, w // 4 : w // 2] = (200, 60, 60)
    img[h // 2 : 3 * h // 4, w // 3 : 2 * w // 3] = (40, 90, 180)
    return np.clip(img, 0, 255).astype(np.uint8)


def _payload(h, w, num_steps, cuda_graph, jpeg=0):
    """Build a representative 3-camera request at the given frame size.

    ``jpeg`` > 0 encodes frames as 1-D uint8 JPEG buffers, matching what the
    optimized client sends (the server's ``_to_pil`` decodes them).
    """
    img = _synth_frame(h, w)
    if jpeg > 0:
        import io as _io

        from PIL import Image as _Image

        buf = _io.BytesIO()
        _Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=jpeg)
        img = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    p = {
        "left_cam": img,
        "top_cam": img,
        "right_cam": img,
        "instruction": "pick up the object",
        "state": np.zeros(14, dtype=np.float32),
        "normalization_tag": "yam_dual_molmoact2",
        "num_steps": num_steps,
    }
    if cuda_graph:
        p["enable_cuda_graph"] = True
    return p


def _run(sess, url, payload, reps, timeout):
    """Warm up once (discarded), then time ``reps`` calls."""
    _call(sess, url, payload, timeout)
    walls, dts, nb = [], [], 0
    for _ in range(reps):
        w, d, nb = _call(sess, url, payload, timeout)
        walls.append(w)
        dts.append(d)
    return walls, dts, nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="192.168.0.172:8202")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--sweep", default="10", help="num_steps values to test")
    ap.add_argument("--scale", default="1.0,0.5,0.25", help="image scale factors")
    ap.add_argument("--jpeg", default="95,85,75", help="JPEG qualities to A/B against raw")
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--no-keepalive", action="store_true", help="also time without a Session")
    ap.add_argument("--hw", type=int, nargs=2, default=[360, 640])
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args()

    url = f"http://{args.server}/act"
    H, W = args.hw
    sess = requests.Session()  # keep-alive: one TCP connection for all calls
    print(f"server={url}  reps={args.reps}  keepalive=on  base={H}x{W}\n")

    print("-- A/B: raw frames vs JPEG (the main Wi-Fi lever) --")
    base_raw = _payload(H, W, 10, args.cuda_graph, jpeg=0)
    walls, dts, nb = _run(sess, url, base_raw, args.reps, args.timeout)
    _summarize("raw uint8 (baseline)", walls, dts, nb)
    for q in [int(s) for s in args.jpeg.split(",") if s.strip()]:
        walls, dts, nb = _run(
            sess, url, _payload(H, W, 10, args.cuda_graph, jpeg=q), args.reps, args.timeout
        )
        _summarize(f"JPEG q={q}", walls, dts, nb)

    print("\n-- num_steps sweep (probes GPU denoiser cost) --")
    for n in [int(s) for s in args.sweep.split(",") if s.strip()]:
        walls, dts, nb = _run(
            sess, url, _payload(H, W, n, args.cuda_graph, jpeg=85), args.reps, args.timeout
        )
        _summarize(f"num_steps={n} (jpeg85)", walls, dts, nb)

    print("\n-- image scale sweep (probes transport cost) --")
    for f in [float(s) for s in args.scale.split(",") if s.strip()]:
        h, w = int(H * f), int(W * f)
        walls, dts, nb = _run(
            sess, url, _payload(h, w, 10, args.cuda_graph, jpeg=0), args.reps, args.timeout
        )
        _summarize(f"raw scale={f} ({h}x{w})", walls, dts, nb)

    if args.no_keepalive:
        print("\n-- keep-alive comparison (raw, full size) --")
        walls, dts, nb = _run(sess, url, base_raw, args.reps, args.timeout)
        _summarize("with Session (keepalive)", walls, dts, nb)
        walls, dts, nb = _run(None, url, base_raw, args.reps, args.timeout)
        _summarize("fresh conn per call", walls, dts, nb)

    print(
        "\nRead it this way: if `transport` >> `gpu`, the link is the bottleneck "
        "(use Ethernet, keep-alive, and/or send JPEG instead of raw arrays). "
        "If `gpu` dominates and is flat across num_steps, the VLM forward is the "
        "floor and only the model/resolution can change it."
    )


if __name__ == "__main__":
    main()
