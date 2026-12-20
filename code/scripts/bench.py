#!/usr/bin/env python3
"""Warm speed: per-tile device forward, per-tile call, and whole `model(...)` calls with a stage breakdown.

    python code/scripts/bench.py --variant isles2022 --profile accurate --out speed.json        # tt backend, a p150
    python code/scripts/bench.py --variant isles2022 --host-only                                  # host stages only
    NNUNET_RESENC_TILE_IO=host NNUNET_RESENC_TRACE=1 python code/scripts/bench.py --variant msd-spleen  # traced tiles

Per tile (tt only, after two untimed calls): `tile_device_ms`, the network forward on the device from an uploaded
input to the logits, with ttnn.synchronize_device; `tile_call_ms`, one PatchForward call (host fp32 tile in, upload,
forward, read-back, fp32 logits out), the unit the sliding window calls. Per volume: the Python API's timing_ms
(`prepare`, `read`, `preprocess`, `network`, `export`, `call`) over --iters calls after --warm calls. p50 / p99 / mean.
With --host-only every tile returns zero logits, so `network` is host work only (tiling, blending).
NNUNET_RESENC_TRACE applies only to the engine's host tile I/O path (NNUNET_RESENC_TILE_IO=host); the default device
tile I/O path runs every tile op by op.
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

SAMPLES = Path(__file__).resolve().parents[1] / "tt_nnunet_resenc" / "samples"


def stats(xs):
    xs = sorted(xs)
    pct = lambda q: xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]  # noqa: E731
    return {"p50": round(pct(50), 3), "p99": round(pct(99), 3), "mean": round(statistics.mean(xs), 3),
            "min": round(xs[0], 3), "max": round(xs[-1], 3), "n": len(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant")
    ap.add_argument("--images", nargs="*", help="one file per channel (default: the shipped sample)")
    ap.add_argument("--backend", choices=["tt", "cpu_fp32"], default="tt")
    ap.add_argument("--profile", choices=["fast", "accurate"])
    ap.add_argument("--weights-dir")
    ap.add_argument("--host-only", action="store_true")
    ap.add_argument("--tile-iters", type=int, default=20)
    ap.add_argument("--warm", type=int, default=1)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import torch
    from tt_nnunet_resenc.api import NnUNetResEnc
    sample = json.loads((SAMPLES / "sample.reference.json").read_text())
    variant = a.variant or sample["variant"]
    images = a.images or [str(SAMPLES / f) for f in sample["images"]]
    backend = "cpu_fp32" if a.host_only else a.backend
    model = NnUNetResEnc.from_pretrained(backend=backend, profile=a.profile, variant=variant,
                                         weights_dir=a.weights_dir, warmup=not a.host_only)
    report = {"variant": variant, "images": [Path(p).name for p in images], "backend": backend,
              "host_only": a.host_only, "profile": model.profile if backend == "tt" else None,
              "trace": os.environ.get("NNUNET_RESENC_TRACE", "0"), "device": model.device_info}
    if backend == "tt":
        from tt_nnunet_resenc.backends import tile_io
        report["tile_io"] = tile_io()
    try:
        bundle, forward = model._runtime(variant)
        x = torch.randn(1, bundle.num_input_channels, *bundle.patch_size)
        report["patch_size"] = bundle.patch_size
        if a.host_only:
            zeros = torch.zeros(1, bundle.num_classes, *bundle.patch_size)
            model._runtimes[variant] = (bundle, lambda t: zeros.clone())
        elif backend == "tt":
            import ttnn
            from tt_nnunet_resenc._vendor.tt_med_common.unet import ops
            net = forward.net
            for _ in range(2):
                forward(x)
            calls = []
            for _ in range(a.tile_iters):
                t0 = time.perf_counter()
                forward(x)
                calls.append((time.perf_counter() - t0) * 1e3)
            report["tile_call_ms"] = stats(calls)
            from tt_nnunet_resenc._vendor.tt_med_common.unet import trace
            trace.release()
            xd = ops.to_device(x, net.device)
            dev = []
            for _ in range(a.tile_iters):
                ttnn.synchronize_device(net.device)
                t0 = time.perf_counter()
                out = net.forward_device(xd)
                ttnn.synchronize_device(net.device)
                dev.append((time.perf_counter() - t0) * 1e3)
                ttnn.deallocate(out["logits"])
            ttnn.deallocate(xd)
            report["tile_device_ms"] = stats(dev)
        runs = []
        for i in range(a.warm + a.iters):
            out = model(images, variant=variant)
            if i >= a.warm:
                runs.append(out.timing_ms)
        report["n_tiles"] = out.n_tiles
        report["network_input_shape"] = out.network_input_shape
        report["volume_ms"] = {k: stats([r[k] for r in runs]) for k in runs[0]}
    finally:
        model.close()
    for k in ("tile_device_ms", "tile_call_ms"):
        if k in report:
            print(f"{k:16s} p50 {report[k]['p50']:10.1f} ms  p99 {report[k]['p99']:10.1f} ms")
    for k, v in report["volume_ms"].items():
        print(f"volume {k:9s} p50 {v['p50']:10.1f} ms  p99 {v['p99']:10.1f} ms")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
