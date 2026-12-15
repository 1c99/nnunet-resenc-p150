#!/usr/bin/env python3
"""Add e2e gates frozen from committed p150 results (packaging/evidence/p150/e2e/*.json written by scripts/e2e.py).

    PYTHONPATH=code python eval/freeze_e2e_gates.py packaging/evidence/p150/e2e/msd-spleen.gate.accurate.json ...

For each result (never a control run) and each metric: the key `[<profile>:]<split>.<metric>_<variant>` gets the
variant's threshold (tt_nnunet_resenc.e2e.THRESHOLDS) and `value_at_freeze` = the result's worst case. A key that
already exists keeps its value_at_freeze and sources; only its threshold follows a tightening (never a loosening). A
result that fails a threshold is refused: a gate is frozen from a green run only.
"""
import json
import subprocess
import sys
from pathlib import Path

from tt_nnunet_resenc.e2e import GATES_PATH, key, passes, split_values, threshold

ROOT = Path(__file__).resolve().parents[1]
NOTE = ("Thresholds per variant (tt_nnunet_resenc.e2e.THRESHOLDS), fixed before that variant's first p150 run and only "
        "tightened with evidence (e2e.TIGHTENED; each entry's `tightened`); value_at_freeze copied from the first green "
        "p150a run of each split and profile (sources); never loosen. Keys of the default profile "
        "(accurate) carry no prefix; fast keys are 'fast:<split>.<metric>_<variant>'. Metrics compare the tt label "
        "map with the fp32 CPU golden of official nnU-Net v2 inference on the same case.")


def main(paths) -> None:
    gates = json.loads(GATES_PATH.read_text()) if GATES_PATH.is_file() else {"version": 1, "note": NOTE, "gates": {}}
    for p in paths:
        res = json.loads((ROOT / p).read_text())
        if res.get("control") or res.get("backend") != "tt":
            raise SystemExit(f"{p}: a control or non-tt run is never a gate source")
        commit = subprocess.check_output(["git", "-C", str(ROOT), "log", "-1", "--format=%cI", "--", p], text=True).strip()
        if not commit:
            raise SystemExit(f"{p}: not committed; freeze only from committed evidence")
        for metric, value in split_values(res).items():
            t = threshold(res["variant"], metric)
            if not passes(value, t["threshold"], t["direction"]):
                raise SystemExit(f"{p}: {metric} {value} fails the threshold {t['threshold']}; not a green run")
            k = key(res["profile"], res["split"], metric, res["variant"])
            if k in gates["gates"]:
                g = gates["gates"][k]
                if g["threshold"] != t["threshold"]:
                    if passes(g["threshold"], t["threshold"], t["direction"]) and g["threshold"] != t["threshold"]:
                        raise SystemExit(f"{k}: {t['threshold']} would loosen {g['threshold']}")
                    g.setdefault("tightened", []).append({"from": g["threshold"], "to": t["threshold"]})
                    g["threshold"] = t["threshold"]
                    print("tightened", k, g["tightened"][-1])
                else:
                    print("kept", k)
                continue
            gates["gates"][k] = {"profile": res["profile"], "threshold": t["threshold"], "direction": t["direction"],
                                 "metric": t["metric"], "value_at_freeze": value, "frozen_at": commit,
                                 "n_cases": len(res["cases"]), "sources": [p]}
            print("froze", k, value)
    gates["gates"] = dict(sorted(gates["gates"].items(), key=lambda kv: (":" in kv[0], kv[0])))
    GATES_PATH.write_text(json.dumps(gates, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
