"""CPU stage: read session outputs, check hashes, run gates G1 to G8 from the files, apply section 8 once."""
import glob
import json
import os

from . import gates
from .decision import DATASETS, decide, summarize
from .io_utils import check_sha256sums


def load_session(out_dir):
    sha_ok, bad = check_sha256sums(out_dir)
    meta = json.load(open(os.path.join(out_dir, "run_meta.json")))
    rows, gate_files = {}, {}
    for p in sorted(glob.glob(os.path.join(out_dir, "results_*_[0-9][0-9].json"))):
        r = json.load(open(p))
        rows.setdefault(r["dataset"], []).append(r)
    for p in sorted(glob.glob(os.path.join(out_dir, "results_gates_*.json"))):
        gate_files[os.path.basename(p)[len("results_gates_"):-5]] = json.load(open(p))
    return dict(dir=out_dir, sha_ok=sha_ok, sha_bad=bad, meta=meta, rows=rows, gates=gate_files)


def evaluate(session_dirs):
    """session_dirs: {'dexycb': S1 output dir, 'panoptic': S2 output dir}. Returns the full result dict."""
    sess = {d: load_session(p) for d, p in session_dirs.items()}
    rows = {d: sorted(sess[d]["rows"].get(d, []), key=lambda r: r["index"]) for d in DATASETS}
    g = {}
    gf = {d: sess[d]["gates"].get(d, {}) for d in DATASETS}
    g["G1"] = all(gf[d].get("G1", {}).get("ok", False) for d in DATASETS)
    g["G2"] = all(gf[d].get("G2", {}).get("ok", False) for d in DATASETS)
    g["G3"] = bool(gf["dexycb"].get("G3", {}).get("ok", False))
    g["G4"] = bool(gf["panoptic"].get("G4", {}).get("ok", False))
    all_rows = rows["dexycb"] + rows["panoptic"]
    complete_rows = [r for r in all_rows if all(a in r.get("arms", {}) for a in ("A0", "B", "C", "D"))]
    g["G5"] = gates.g5(complete_rows) if complete_rows else False
    try:
        g["G6"] = gates.g6(complete_rows) if complete_rows else False
    except KeyError:
        g["G6"] = False
    budget_stop = any(sess[d]["meta"].get("status") == "BUDGET_STOP" for d in DATASETS)
    status_ok = all(sess[d]["meta"].get("status") == "COMPLETE" for d in DATASETS)
    sha_ok = all(sess[d]["sha_ok"] for d in DATASETS)
    g["G7"] = gates.g7(rows, sha_ok, budget_stop) and status_ok
    g["G8"] = all(gates.g8(sess[d]["meta"]) for d in DATASETS)
    complete = (not budget_stop) and all(len(rows[d]) == gates.EXPECTED_SEQS[d] for d in DATASETS) and \
        len(complete_rows) == len(all_rows)
    summ = {}
    if complete and all(g[k] for k in ("G1", "G2", "G3", "G4")):
        summ = {d: summarize(rows[d]) for d in DATASETS}
    dec = decide(summ, g, complete=complete)
    e_ok = None
    if summ and "E" in summ["dexycb"]["mean"]:
        e_ok = gates.e_reproduces(summ["dexycb"]["mean"]["E"]["AJ"])
    return dict(gates=g, gate_values=gf, complete=complete, summary=summ, decision=dec, arm_E_reproduces=e_ok,
                gpu_hours={d: sess[d]["meta"].get("wall_h") for d in DATASETS},
                status={d: sess[d]["meta"].get("status") for d in DATASETS},
                sha_bad={d: sess[d]["sha_bad"] for d in DATASETS})
