#!/usr/bin/env python3
"""Smoke test of a running nnunet-resenc-p150 server. Standard library only (Python 3.9+).

    python3 code/tt_nnunet_resenc/server/smoke_test.py --url http://127.0.0.1:20000 --wait 600 --expect-backend tt
    # a served container package, one serve profile (code/scripts/container_smoke.sh runs this):
    python3 code/tt_nnunet_resenc/server/smoke_test.py --url http://127.0.0.1:20000 --wait 600 --expect-backend tt \
        --manifest <out>/nnunet-resenc-p150/tt_kernel_manifest.json [--profile fast] --out smoke.json

Prints one line, `PASS ...` or `FAIL ...`, and exits 0 or 1. Checks:
  * /health reports ok within --wait seconds; /info and /v1/models answer;
  * /info backend == --expect-backend; with the tt backend, /info profile == --profile (or the manifest's default);
  * POST /predict of the shipped sample returns 200 with the documented keys;
  * the returned label map agrees with the stored fp32 CPU reference of the sample within the frozen sample gate of the served profile
    (the cpu_fp32 backend must reproduce it exactly);
  * a malformed request returns 400.
"""
import argparse
import base64
import gzip
import json
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLES = HERE.parent / "samples"
REFERENCE = SAMPLES / "sample.reference.json"       # variant, channel files, fp32 CPU label map sha256 and file
GATES = HERE.parent / "tests" / "test_e2e_device.gates.json"


def reference_gate(variant, profile=None) -> float:
    """The frozen e2e gate sample.voxel_label_agreement_<variant> of `profile`; the strictest profile's when there is
    none (the cpu_fp32 backend, whose map must also match the reference exactly)."""
    rows = json.loads(GATES.read_text())["gates"]
    name = "sample.voxel_label_agreement_" + variant.replace("-", "_")
    return max(v["threshold"] for k, v in rows.items()
               if k.split(":", 1)[-1] == name and (profile is None or v["profile"] == profile))

REQUIRED_KEYS = ("model", "variant", "backend", "shape_zyx", "label_image_sha256", "voxel_counts",
                 "network_input_shape", "n_tiles", "segmentation", "timing_ms")


def http(method, url, body=None, timeout=7200.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw or b"{}")
        except ValueError:
            return e.code, {"raw": raw[:300].decode("latin-1")}


def process_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_ready(base, wait_s, pid=None):
    deadline = time.monotonic() + wait_s
    last = {}
    while True:
        if pid is not None and not process_alive(pid):
            return {"status": "exited", "error": f"server process {pid} exited before /health was ok"}
        try:
            _, last = http("GET", base + "/health", timeout=10)
            if last.get("status") in ("ok", "error"):
                return last
        except OSError as e:
            last = {"status": "unreachable", "error": str(e)}
        if time.monotonic() >= deadline:
            return last
        time.sleep(2)


def nifti_voxels(raw):
    """(shape, voxel bytes) of a NIfTI-1 file with uint8 / int8 data, gzip or not."""
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    end = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
    dim = struct.unpack(end + "8h", raw[40:56])
    datatype, bitpix = struct.unpack(end + "hh", raw[70:74])
    if bitpix != 8:
        raise ValueError(f"expected an 8-bit label map, got datatype {datatype} bitpix {bitpix}")
    offset = int(struct.unpack(end + "f", raw[108:112])[0])
    shape = tuple(dim[1:1 + dim[0]])
    n = 1
    for s in shape:
        n *= s
    return shape, raw[offset:offset + n]


def default_profile(manifest):
    text = Path(manifest).read_text()
    if manifest.endswith(".json"):
        m = json.loads(text)
        c = m.get("container") or m
        return c.get("default_profile")
    hit = re.search(r"^default_profile:\s*\"?([\w-]+)", text, re.M)
    return hit.group(1) if hit else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--wait", type=float, default=0.0, help="seconds to wait for /health == ok")
    ap.add_argument("--pid", type=int, help="server process id: stop waiting as soon as it exits")
    ap.add_argument("--expect-backend", default="tt", choices=["tt", "cpu_fp32"])
    ap.add_argument("--profile", help="serve profile expected in /info (default: the manifest's default)")
    ap.add_argument("--manifest", help="tt_kernel_manifest.json of a staged package, or tt-model.yaml")
    ap.add_argument("--out", type=Path, help="write the /predict response here")
    ap.add_argument("--timeout", type=float, default=7200.0, help="seconds to wait for the /predict response")
    a = ap.parse_args(argv)
    base = a.url.rstrip("/")
    fails = []

    health = wait_ready(base, a.wait, a.pid)
    if health.get("status") != "ok":
        print(f"FAIL nnunet-resenc-p150 /health={health.get('status')!r} error={health.get('error')!r}")
        return 1
    code, info = http("GET", base + "/info", timeout=30)
    if code != 200:
        fails.append(f"/info HTTP {code}")
    code, models = http("GET", base + "/v1/models", timeout=30)
    if code != 200 or not models.get("data"):
        fails.append(f"/v1/models HTTP {code}")
    profile = a.profile or (default_profile(a.manifest) if a.manifest else None)
    if info.get("backend") != a.expect_backend:
        fails.append(f"/info backend {info.get('backend')!r} != {a.expect_backend!r}")
    if a.expect_backend == "tt" and profile and info.get("profile") != profile:
        fails.append(f"/info profile {info.get('profile')!r} != {profile!r}")

    ref = json.loads(REFERENCE.read_text())
    body = {"variant": ref["variant"], "images": [{"format": "nifti", "data": base64.b64encode(
        (SAMPLES / f).read_bytes()).decode()} for f in ref["images"]]}
    t0 = time.perf_counter()
    code, out = http("POST", base + "/predict", body, timeout=a.timeout)
    rtt_s = time.perf_counter() - t0
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({k: v for k, v in out.items() if k != "segmentation"}, indent=1) + "\n")
    agreement = None
    if code != 200:
        fails.append(f"/predict HTTP {code}: {str(out)[:300]}")
    else:
        fails += [f"missing key {k!r}" for k in REQUIRED_KEYS if k not in out]
        if "segmentation" in out:
            shape, got = nifti_voxels(base64.b64decode(out["segmentation"]["data"]))
            ref_shape, want = nifti_voxels((SAMPLES / ref["reference_seg"]).read_bytes())
            if shape != ref_shape or list(out["shape_zyx"]) != ref["shape_zyx"]:
                fails.append(f"shape {shape} != reference {ref_shape}")
            else:
                agreement = sum(1 for x, y in zip(got, want) if x == y) / len(want)
                limit = reference_gate(ref["variant"], info.get("profile"))
                if not agreement >= limit:
                    fails.append(f"voxel_label_agreement {agreement:.5f} < {limit}")
                if a.expect_backend == "cpu_fp32" and out["label_image_sha256"] != ref["label_image_sha256"]:
                    fails.append("cpu_fp32 label map differs from the stored fp32 CPU reference")
    code, bad = http("POST", base + "/predict", {"images": [{"format": "nifti", "data": "not base64!"}]}, timeout=60)
    if code != 400:
        fails.append(f"malformed request answered {code}, expected 400")

    summary = (f"backend={info.get('backend')} profile={info.get('profile')} variant={out.get('variant')} "
               f"n_tiles={out.get('n_tiles')} voxel_label_agreement={agreement} rtt_s={rtt_s:.1f}")
    print(("FAIL " if fails else "PASS ") + "nnunet-resenc-p150 " + summary + ("" if not fails else " :: " + "; ".join(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
