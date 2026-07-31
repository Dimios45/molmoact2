"""Throughput benchmark: which server/client setup should we actually deploy.

Latency alone is the wrong yardstick for a chunked policy. The eval loop runs
one inference, then executes ``chunk_len`` actions at ``control_hz``, so what
matters is the duty cycle:

    cycle_s   = chunk_len / control_hz + latency      (sequential)
    duty      = (chunk_len / control_hz) / cycle_s    (fraction of time moving)
    actions/s = chunk_len / cycle_s                   (effective throughput)

With prefetch (inference for chunk N+1 overlapped with executing chunk N) the
latency term disappears as long as latency < chunk duration, so duty -> 100%.
This script measures real latency per configuration and reports both.

It sweeps the two levers that are free to change at request time:
transport (raw vs JPEG) and ``enable_cuda_graph``, which the /act payload
accepts per call regardless of how the server was started.

    examples/yam/.venv/bin/python examples/yam/run/bench_throughput.py \
        --server 192.168.0.172:8202
"""

import argparse
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import json_numpy
import numpy as np
import requests

json_numpy.patch()


def _synth_frame(h, w):
    """Smooth scene-like frame; random noise would understate JPEG's win."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = yy / max(h - 1, 1) * 140 + xx / max(w - 1, 1) * 90
    img = np.stack([base, base * 0.7 + 40, 200 - base * 0.5], axis=-1)
    img[h // 4 : h // 2, w // 4 : w // 2] = (200, 60, 60)
    img[h // 2 : 3 * h // 4, w // 3 : 2 * w // 3] = (40, 90, 180)
    return np.clip(img, 0, 255).astype(np.uint8)


def _encode(img, jpeg):
    """JPEG-encode to a 1-D uint8 buffer (what the optimized client sends)."""
    if jpeg <= 0:
        return img
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=jpeg)
    return np.frombuffer(buf.getvalue(), dtype=np.uint8)


def _payload(h, w, jpeg, cuda_graph, num_steps=10):
    """One representative 3-camera request."""
    img = _encode(_synth_frame(h, w), jpeg)
    return {
        "left_cam": img,
        "top_cam": img,
        "right_cam": img,
        "instruction": "pick up the object",
        "state": np.zeros(14, dtype=np.float32),
        "normalization_tag": "yam_dual_molmoact2",
        "num_steps": num_steps,
        "enable_cuda_graph": bool(cuda_graph),
    }


def _call(sess, url, body, timeout):
    """POST a pre-serialized body; return (wall_s, server_dt_ms, n_actions)."""
    t0 = time.perf_counter()
    r = sess.post(url, data=body, timeout=timeout, headers={"Content-Type": "application/json"})
    wall = time.perf_counter() - t0
    r.raise_for_status()
    out = json_numpy.loads(r.text)
    return wall, float(out.get("dt_ms", 0.0)), len(np.asarray(out["actions"]))


def measure(url, jpeg, cuda_graph, reps, timeout, hw):
    """Time ``reps`` sequential calls after one discarded warmup."""
    sess = requests.Session()
    body = json_numpy.dumps(_payload(hw[0], hw[1], jpeg, cuda_graph))
    _call(sess, url, body, timeout)  # warmup / graph capture, discarded
    walls, dts, n = [], [], 0
    for _ in range(reps):
        w, d, n = _call(sess, url, body, timeout)
        walls.append(w)
        dts.append(d)
    sess.close()
    return {
        "wall": statistics.median(walls),
        "gpu": statistics.median(dts) / 1000.0,
        "p95": sorted(walls)[max(0, int(0.95 * len(walls)) - 1)],
        "jitter": max(walls) - min(walls),
        "bytes": len(body),
        "chunk": n,
    }


def report(label, m, control_hz):
    """Print latency plus the duty-cycle numbers that decide the deployment."""
    chunk_s = m["chunk"] / control_hz
    seq_cycle = chunk_s + m["wall"]
    seq_duty = chunk_s / seq_cycle
    seq_aps = m["chunk"] / seq_cycle
    pre_aps = m["chunk"] / max(chunk_s, m["wall"])  # prefetch: bounded by the slower stage
    pre_duty = min(1.0, chunk_s / max(chunk_s, m["wall"]))
    print(
        f"{label:<28} lat={m['wall']:5.3f}s gpu={m['gpu']:5.3f}s p95={m['p95']:5.3f}s "
        f"{m['bytes']/1e6:5.2f}MB | seq: {seq_duty*100:4.1f}% duty {seq_aps:4.1f} act/s "
        f"| prefetch: {pre_duty*100:5.1f}% {pre_aps:4.1f} act/s"
    )
    return seq_aps, pre_aps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="192.168.0.172:8202")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--control-hz", type=float, default=30.0)
    ap.add_argument("--hw", type=int, nargs=2, default=[360, 640])
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--skip-concurrency", action="store_true")
    args = ap.parse_args()

    url = f"http://{args.server}/act"
    print(f"server={url}  reps={args.reps}  control_hz={args.control_hz}  frames={args.hw}\n")
    print("Legend: seq = one inference then execute the chunk; prefetch = inference")
    print("        for chunk N+1 overlapped with executing chunk N.\n")

    combos = [
        ("raw + graph off", 0, False),
        ("raw + graph ON", 0, True),
        ("JPEG q95 + graph off", 95, False),
        ("JPEG q95 + graph ON", 95, True),
    ]
    results = {}
    for label, jpeg, graph in combos:
        try:
            m = measure(url, jpeg, graph, args.reps, args.timeout, args.hw)
            results[label] = (m, *report(label, m, args.control_hz))
        except Exception as exc:
            print(f"{label:<28} FAILED: {str(exc)[:70]}")

    if results:
        best = min(results.items(), key=lambda kv: kv[1][0]["wall"])
        print(f"\nLowest latency: {best[0]} at {best[1][0]['wall']:.3f}s")

    # Does the server overlap concurrent requests, or serialize them? It holds a
    # coarse lock around predict_action, so 2 in flight should NOT beat 1 --
    # confirming that prefetch hides latency but cannot raise server throughput.
    if not args.skip_concurrency:
        print("\n-- concurrency: does 2 in flight beat 1? (tests the server lock) --")
        sess = requests.Session()
        body = json_numpy.dumps(_payload(args.hw[0], args.hw[1], 95, True))
        _call(sess, url, body, args.timeout)
        for n in (1, 2):
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n) as pool:
                list(pool.map(lambda _: _call(sess, url, body, args.timeout), range(2 * n)))
            el = time.perf_counter() - t0
            print(f"  {n} concurrent: {2*n} calls in {el:5.2f}s -> {2*n/el:4.2f} req/s")
        sess.close()


if __name__ == "__main__":
    main()
