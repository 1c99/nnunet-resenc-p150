#!/usr/bin/env python3
"""Warm served latency: POST /predict of the same case --iters times after --warm requests to a running server.

    python eval/served_bench.py --url http://127.0.0.1:20417 --images ct.nii.gz --variant msd-spleen --out x.json

Records the client round trip and the server's timing_ms per request, with p50 / p99 / mean. Standard library only.
"""
import argparse
import base64
import json
import statistics
import time
import urllib.request
from pathlib import Path


def stats(xs):
    xs = sorted(xs)
    pct = lambda q: xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]  # noqa: E731
    return {"p50": round(pct(50), 3), "p99": round(pct(99), 3), "mean": round(statistics.mean(xs), 3), "n": len(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--variant")
    ap.add_argument("--warm", type=int, default=1)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    body = {"images": [{"format": "nifti", "data": base64.b64encode(Path(p).read_bytes()).decode()} for p in a.images],
            "return_segmentation": True}
    if a.variant:
        body["variant"] = a.variant
    data = json.dumps(body).encode()
    info = json.loads(urllib.request.urlopen(a.url + "/info", timeout=30).read())
    rtt, timings = [], []
    for i in range(a.warm + a.iters):
        req = urllib.request.Request(a.url + "/predict", data=data, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        out = json.loads(urllib.request.urlopen(req, timeout=7200).read())
        dt = (time.perf_counter() - t0) * 1e3
        if i >= a.warm:
            rtt.append(dt)
            timings.append(out["timing_ms"])
    rep = {"variant": out["variant"], "images": [Path(p).name for p in a.images], "backend": info["backend"],
           "profile": info["profile"], "device": info.get("device"), "n_tiles": out["n_tiles"],
           "network_input_shape": out["network_input_shape"], "request_bytes": len(data),
           "client_rtt_ms": stats(rtt), "server_timing_ms": {k: stats([t[k] for t in timings]) for k in timings[0]}}
    print(json.dumps({"client_rtt_ms": rep["client_rtt_ms"], "total": rep["server_timing_ms"]["total"]}))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
