#!/usr/bin/env python3
"""tt-model.yaml from eval/tt-model.card.tmpl.yaml: the template's markers are replaced with tables and numbers
computed from the committed evidence (eval/card_tables.py), so every card number has a source in
packaging/CARD_SOURCES.md.

    PYTHONPATH=code python eval/render_card.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import card_tables as ct  # noqa: E402


def indent(text: str) -> str:
    return "\n".join(("    " + line) if line else "" for line in text.splitlines())


def e2e_results():
    out = []
    for p in sorted((ROOT / ct.P150 / "e2e").glob("*.json")):
        d = json.loads(p.read_text())
        if not d.get("control"):
            out.append((str(p.relative_to(ROOT)), d))
    return out


def precision():
    """Worst voxel agreement over every case run, and worst per-variant mean Dice vs fp32, with sources."""
    runs = e2e_results()
    rel_v, d_v, c_v = min(((r, d, c) for r, d in runs for c in d["cases"]), key=lambda t: t[2]["voxel_label_agreement"])
    rel_d, d_d, c_d = min(((r, d, c) for r, d in runs for c in d["cases"]), key=lambda t: t[2]["dice_vs_fp32_mean"])
    i_v = [c["id"] for c in d_v["cases"]].index(c_v["id"])
    i_d = [c["id"] for c in d_d["cases"]].index(c_d["id"])
    v = ct.cite(c_v["voxel_label_agreement"], ".5f", rel_v, f"cases[{i_v}].voxel_label_agreement")
    dc = ct.cite(c_d["dice_vs_fp32_mean"], ".4f", rel_d, f"cases[{i_d}].dice_vs_fp32_mean")
    return (f"{v} of voxels (`{d_v['variant']}` {c_v['id']}, {d_v['profile']})",
            f"{dc} (`{d_d['variant']}` {c_d['id']}, {d_d['profile']})")


def controls_sentence():
    gates = json.loads((ROOT / "code/tt_nnunet_resenc/tests/test_pcc_device.gates.json").read_text())["variants"]
    parts = []
    for v, g in gates.items():
        rel = f"{ct.P150}/stage_pcc/{v}.{g['case']}.json"
        r = json.loads((ROOT / rel).read_text())["profiles"]["accurate"]
        parts.append(f"`{v}` input mirrored along W: min stage PCC "
                     f"{ct.cite(r['control_input_flip']['min_stage_pcc'], '.4f', rel, 'profiles.accurate.control_input_flip.min_stage_pcc')}, "
                     f"argmax {ct.cite(r['control_input_flip']['argmax_agreement'], '.4f', rel, 'profiles.accurate.control_input_flip.argmax_agreement')}; "
                     f"enc1 kernels mirrored along W: min stage PCC "
                     f"{ct.cite(r['control_kernel_flip']['min_stage_pcc'], '.4f', rel, 'profiles.accurate.control_kernel_flip.min_stage_pcc')}, "
                     f"argmax {ct.cite(r['control_kernel_flip']['argmax_agreement'], '.5f', rel, 'profiles.accurate.control_kernel_flip.argmax_agreement')}")
    stage = "; ".join(parts)
    e2e = []
    for p in sorted((ROOT / ct.P150 / "e2e").glob("*.json")):
        d = json.loads(p.read_text())
        if d.get("control"):
            rel = str(p.relative_to(ROOT))
            what = {"kernel_flip": "enc1 kernels mirrored", "kernel_flip_all": "every conv kernel mirrored",
                    "tile_offset": "tile logits shifted 8 voxels along W"}[d["control"]]
            e2e.append(f"`{d['variant']}` {' and '.join(c['id'] for c in d['cases'])} with {what}: worst voxel agreement "
                       f"{ct.cite(d['worst']['voxel_label_agreement'], '.5f', rel, 'worst.voxel_label_agreement')}, Dice "
                       f"{ct.cite(d['worst']['dice_vs_fp32'], '.4f', rel, 'worst.dice_vs_fp32')}")
    return (f"every stage gate above fails for both controls, each by PCC and by tile argmax ({stage}; accurate, the "
            f"fast values differ by under 0.001). End to end, through the production path on the gate cases of each "
            f"variant, every control fails the frozen e2e gates: " + "; ".join(e2e) + ".")


def both_ways() -> int:
    n = 0
    for p in (ROOT / ct.P150 / "e2e").glob("*.device_io.json"):
        host = p.with_name(p.name.replace(".device_io", ""))
        if host.is_file():
            n += len(json.loads(p.read_text())["cases"])
    return n


def speed_notes():
    sp = ROOT / ct.P150 / "speed"
    rel = lambda n: f"{ct.P150}/speed/{n}"  # noqa: E731
    acc_h = json.loads((sp / "msd-spleen.spleen_17.accurate.json").read_text())
    fast_h = json.loads((sp / "msd-spleen.spleen_17.fast.json").read_text())
    acc_d = json.loads((sp / "msd-spleen.spleen_17.accurate.device_io.json").read_text())
    tr_h = json.loads((sp / "msd-spleen.spleen_17.accurate.trace.json").read_text())
    spider = json.loads((sp / "spider.SPIDER_1_t2.accurate.device_io.json").read_text())
    blk = f"{ct.CONV3D_BLOCKS}/"
    acc_b = json.loads((sp / blk / "msd-spleen.spleen_17.accurate.device_io.json").read_text())
    fast_b = json.loads((sp / blk / "msd-spleen.spleen_17.fast.device_io.json").read_text())
    c = lambda d, n, k, sub=None: ct.cite(d[k][sub]["p50"] if sub else d[k]["p50"], ".0f", rel(n), f"{k}{'.' + sub if sub else ''}.p50")  # noqa: E731
    return (f"The device forward of one 80 x 256 x 256 `msd-spleen` tile takes "
            f"{c(acc_h, 'msd-spleen.spleen_17.accurate.json', 'tile_device_ms')} ms in `accurate` and "
            f"{c(fast_h, 'msd-spleen.spleen_17.fast.json', 'tile_device_ms')} ms in `fast`, so HiFi4 against HiFi2 "
            f"matmuls costs about 1% here. Tile I/O `device` (the default; `NNUNET_RESENC_TILE_IO=host` selects the "
            f"engine's own path) moves only the real channels across PCIe and pads and re-lays them out on the device: "
            f"the tile call falls from {c(acc_h, 'msd-spleen.spleen_17.accurate.json', 'tile_call_ms')} ms to "
            f"{c(acc_d, 'msd-spleen.spleen_17.accurate.device_io.json', 'tile_call_ms')} ms. The two paths gave bit-identical "
            f"logits in every configuration tested (`test_tile_io_device.py`: the real `msd-spleen` checkpoint on one "
            f"80 x 256 x 256 tile in both profiles, and random weights on the `isles2022` 2-channel 80 x 96 x 80 and "
            f"the `msd-spleen` 16 x 64 x 64 tiles in `accurate`) and identical label maps on all {both_ways()} cases run both ways "
            f"(`test_e2e_gates.py`). Of the "
            f"{c(acc_d, 'msd-spleen.spleen_17.accurate.device_io.json', 'volume_ms', 'call')} ms whole spleen_17 call, "
            f"{c(acc_d, 'msd-spleen.spleen_17.accurate.device_io.json', 'volume_ms', 'network')} ms is the sliding "
            f"window (27 tiles and blending); nnU-Net preprocessing "
            f"({c(acc_d, 'msd-spleen.spleen_17.accurate.device_io.json', 'volume_ms', 'preprocess')} ms) and export "
            f"({c(acc_d, 'msd-spleen.spleen_17.accurate.device_io.json', 'volume_ms', 'export')} ms) run on the host "
            f"CPU. For `spider` the export is the largest host part: nnU-Net resamples all 20 class logits back to the input grid on the "
            f"CPU ({ct.cite(spider['volume_ms']['export']['p50'], '.0f', rel('spider.SPIDER_1_t2.accurate.device_io.json'), 'volume_ms.export.p50')} ms "
            f"of {ct.cite(spider['volume_ms']['call']['p50'], '.0f', rel('spider.SPIDER_1_t2.accurate.device_io.json'), 'volume_ms.call.p50')} ms "
            f"for SPIDER_1_t2). Trace replay of the tile forward (host tile I/O) did not make the tile call faster "
            f"({c(tr_h, 'msd-spleen.spleen_17.accurate.trace.json', 'tile_call_ms')} ms traced against "
            f"{c(acc_h, 'msd-spleen.spleen_17.accurate.json', 'tile_call_ms')} ms op by op) and gave the same label maps "
            f"on the `msd-spleen` gate cases in both profiles (`{ct.P150}/trace_equal.json`), so it stays off. "
            f"tt-med-common 0.4.1 (2026-12-19) picks conv3d output blocks from a p150a sweep of every conv of this "
            f"network (256 or 512 voxels a block instead of 64; channel blocks, so the reduction order, unchanged): the "
            f"tile forward falls to {c(acc_b, blk + 'msd-spleen.spleen_17.accurate.device_io.json', 'tile_device_ms')} ms "
            f"in `accurate` and {c(fast_b, blk + 'msd-spleen.spleen_17.fast.device_io.json', 'tile_device_ms')} ms in "
            f"`fast`, and every device output is bit-identical (`{ct.P150}/bitcheck/conv3d_blocks_diff.txt`). Niced CPU "
            f"jobs of other sessions ran beside that run (`{ct.P150}/conv3d_blocks/card_run.log` has the load), so its "
            f"whole-call times, which the host bounds, are not comparable with the rows above.")


def main():
    s = (ROOT / "eval" / "tt-model.card.tmpl.yaml").read_text()
    s = s.replace("SPEED_NOTES", speed_notes())
    vox, dice = precision()
    s = s.replace("TABLE_ACC", indent(ct.accuracy())).replace("TABLE_STAGE", indent(ct.stages()))
    s = s.replace("TABLE_SPEED", indent(ct.speed())).replace("CONTROLS", controls_sentence())
    s = s.replace("PRECISION_MIN", vox).replace("DICE_MIN", dice)
    (ROOT / "tt-model.yaml").write_text(s)
    ct.write_sources()


if __name__ == "__main__":
    main()
