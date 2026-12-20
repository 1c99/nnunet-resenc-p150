#!/usr/bin/env python3
"""Print the card's accuracy, stage and speed tables from the committed evidence, and write
packaging/CARD_SOURCES.md (every number with its file and key) and <P150>/index.json (every p150 result file of the
platform the card cites, with the device it ran on). P150 is that platform's evidence folder.

    PYTHONPATH=code python eval/card_tables.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P150 = "packaging/evidence/p150/wavefive-r7-9700x"
VARIANTS = ("msd-spleen", "spider", "isles2022")
SPLIT_NAME = {"sample": "sample", "gate": "gate", "heldout": "held-out"}
sources = []


def load(rel):
    return json.loads((ROOT / rel).read_text())


def cite(value, fmt, rel, key):
    s = format(value, fmt)
    sources.append((s, rel, key))
    return s


def e2e_cell(variant, split, profile, metric):
    """The served path's result (device tile I/O) when it ran, else the host tile I/O run (bit-identical maps)."""
    rel = f"{P150}/e2e/{variant}.{split}.{profile}.device_io.json"
    if not (ROOT / rel).is_file():
        rel = rel.replace(".device_io", "")
    if not (ROOT / rel).is_file():
        return "–"
    v = load(rel)["worst"][metric]
    return "not run on ttsim; p150a " + cite(v, ".5f" if metric == "dice_vs_fp32" else ".7f", rel, f"worst.{metric}")


def n_cases(variant, split):
    g = ROOT / "eval" / "goldens" / f"{variant}.{split}.json"
    return len(json.loads(g.read_text())["cases"]) if g.is_file() else 0


def accuracy():
    rows = ["| eval | split | this package, fast (ttsim) | this package, accurate (ttsim) | fp32 CPU reference | N |",
            "| --- | --- | --- | --- | --- | --- |"]
    for v in VARIANTS:
        for split in ("sample", "gate", "heldout"):
            if not n_cases(v, split):
                continue
            for metric, label in (("voxel_label_agreement", "voxel label agreement with fp32 CPU, worst case"),
                                  ("dice_vs_fp32", "mean Dice vs the fp32 CPU label map, worst case")):
                rows.append(f"| `{v}`, {label} | {SPLIT_NAME[split]} | {e2e_cell(v, split, 'fast', metric)} | "
                            f"{e2e_cell(v, split, 'accurate', metric)} | 1 | {n_cases(v, split)} |")
    return "\n".join(rows)


def stages():
    gates = load("code/tt_nnunet_resenc/tests/test_pcc_device.gates.json")["variants"]
    rows = ["| stage | PCC gate | fast (ttsim) | accurate (ttsim) | N |", "| --- | --- | --- | --- | --- |"]
    for v, g in gates.items():
        rel = f"{P150}/stage_pcc/{v}.{g['case']}.json"
        run = load(rel)["profiles"]
        gate = g["profiles"]
        for what, key in (("minimum over every stage (stem, encoder, decoder, logits)", "min_stage_pcc"),
                          ("tile argmax agreement", "argmax_agreement")):
            gk = "stage_pcc_min" if key == "min_stage_pcc" else "argmax_agreement_min"
            cells = [("not run on ttsim; p150a " + cite(run[p][key], ".6f", rel, f"profiles.{p}.{key}")) if p in run
                     else "–" for p in ("fast", "accurate")]
            rows.append(f"| `{v}`, {what} ({g['case']}) | {gate['fast'][gk]} (fast), {gate['accurate'][gk]} "
                        f"(accurate) | {cells[0]} | {cells[1]} | 1 |")
    return "\n".join(rows)


def controls():
    out = []
    gates = load("code/tt_nnunet_resenc/tests/test_pcc_device.gates.json")["variants"]
    for v, g in gates.items():
        rel = f"{P150}/stage_pcc/{v}.{g['case']}.json"
        r = load(rel)["profiles"]["accurate"]
        for c in ("control_input_flip", "control_kernel_flip"):
            out.append(f"{v} {c}: min stage PCC {cite(r[c]['min_stage_pcc'], '.4f', rel, f'profiles.accurate.{c}.min_stage_pcc')}"
                       f", argmax {cite(r[c]['argmax_agreement'], '.5f', rel, f'profiles.accurate.{c}.argmax_agreement')}")
    for p in sorted((ROOT / P150 / "e2e").glob("*.json")):
        d = json.loads(p.read_text())
        if d.get("control"):
            rel = str(p.relative_to(ROOT))
            out.append(f"{d['variant']} {d['split']} {d['profile']} e2e control {d['control']}: voxel agreement "
                       f"{cite(d['worst']['voxel_label_agreement'], '.5f', rel, 'worst.voxel_label_agreement')}, Dice vs fp32 "
                       f"{cite(d['worst']['dice_vs_fp32'], '.4f', rel, 'worst.dice_vs_fp32')}")
    return "\n".join(out)


CONV3D_BLOCKS = "conv3d_blocks"   # speed/ subfolder: runs with tt-med-common 0.4.1's conv3d output blocks


def speed():
    rows = ["| variant, case (tiles of size) | profile | tile I/O | trace | conv3d blocks | device forward per tile | tile call | whole call: network | whole call: total |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    sp = ROOT / P150 / "speed"
    for p in sorted(sp.glob("*.json")) + sorted(sp.glob(f"{CONV3D_BLOCKS}/*.json")):
        d = json.loads(p.read_text())
        rel = str(p.relative_to(ROOT))
        ms = lambda k, sub: cite(d[k][sub]["p50"] if sub else d[k]["p50"], ".0f", rel, f"{k}{'.' + sub if sub else ''}.p50") + " ms"  # noqa: E731
        case = ", ".join(i.replace(".nii.gz", "").replace("sub-", "").replace("_ses-0001", "") for i in d["images"])
        rows.append(f"| `{d['variant']}`, {case} ({d['n_tiles']} of {' x '.join(map(str, d['patch_size']))}) | "
                    f"{d['profile']} | {d.get('tile_io', 'host')} | {'on' if d['trace'] == '1' else 'off'} | "
                    f"{'256 / 512 voxels (2026-12-19)' if p.parent.name == CONV3D_BLOCKS else '64 voxels'} | "
                    f"{ms('tile_device_ms', None)} | {ms('tile_call_ms', None)} | {ms('volume_ms', 'network')} | "
                    f"{ms('volume_ms', 'call')} |")
    rows += ["", "| served `POST /predict`, `msd-spleen` | profile | conv3d blocks | client round trip | server total |",
             "| --- | --- | --- | --- | --- |"]
    sv = ROOT / P150 / "server"
    for p in sorted(sv.glob("*.served.*.json")) + sorted(sv.glob(f"{CONV3D_BLOCKS}/*.served.*.json")):
        d = json.loads(p.read_text())
        rel = str(p.relative_to(ROOT))
        case = ", ".join(i.replace(".nii.gz", "") for i in d["images"])
        rows.append(f"| {case} ({d['n_tiles']} tiles) | {d['profile']} | "
                    f"{'256 / 512 voxels (2026-12-19)' if p.parent.name == CONV3D_BLOCKS else '64 voxels'} | "
                    f"{cite(d['client_rtt_ms']['p50'], '.0f', rel, 'client_rtt_ms.p50')} ms | "
                    f"{cite(d['server_timing_ms']['total']['p50'], '.0f', rel, 'server_timing_ms.total.p50')} ms |")
    return "\n".join(rows)


def main():
    for name, f in (("accuracy", accuracy), ("stages", stages), ("controls", controls), ("speed", speed)):
        print(f"## {name}\n\n{f()}\n")
    write_sources()


def write_sources():
    lines = ["# Card sources", "", "Every number in `tt-model.yaml` card performance tables, with the committed file and key "
             "it was copied from (written by `eval/card_tables.py`).", "", "| number | file | key |", "| --- | --- | --- |"]
    lines += [f"| {s} | `{rel}` | `{k}` |" for s, rel, k in sources]
    (ROOT / "packaging" / "CARD_SOURCES.md").write_text("\n".join(lines) + "\n")
    index = []
    for p in sorted((ROOT / P150).rglob("*.json")):
        if p.name in ("index.json", "platform.json"):
            continue
        d = json.loads(p.read_text())
        index.append({"file": str(p.relative_to(ROOT)), "device": d.get("device"),
                      "what": {k: d[k] for k in ("variant", "split", "case", "profile", "control") if d.get(k)}})
    (ROOT / P150 / "index.json").write_text(json.dumps({"board": "p150a", "tt_metal": "18b718f8 (v0.81.0-rc1)",
                                                        "results": index}, indent=1) + "\n")


if __name__ == "__main__":
    main()
