"""PREREG section 8: dataset summaries and the GO / KILL / INCONCLUSIVE decision."""
import math

import numpy as np

from .stats import bootstrap_ci

DATASETS = ("dexycb", "panoptic")
DECISION_ARMS = ("A0", "B", "C", "D")
G1_MIN = 5.0
G2_MIN = 2.0
OA_TOL = 5.0
PATH_LO, PATH_HI = 0.8, 1.25


def summarize(rows):
    """rows: list of per-sequence dicts with rows[i]['arms'][arm] = {'AJ','OA','delta_avg','path_len'}."""
    arms = [a for a in ("A0", "B", "C", "D", "D_tri", "E") if all(a in r["arms"] for r in rows)]
    mean = {a: {m: float(np.mean([r["arms"][a][m] for r in rows])) for m in ("AJ", "OA", "delta_avg", "path_len")}
            for a in arms}
    d1 = [r["arms"]["D"]["AJ"] - r["arms"]["A0"]["AJ"] for r in rows]
    best = "B" if mean["B"]["AJ"] >= mean["C"]["AJ"] else "C"
    d2 = [r["arms"]["D"]["AJ"] - r["arms"][best]["AJ"] for r in rows]
    g1, g2 = float(np.mean(d1)), float(np.mean(d2))
    lo1, hi1 = bootstrap_ci(d1)
    lo2, hi2 = bootstrap_ci(d2)
    diag = {}
    for a in ("C", "D"):
        diag[a] = dict(OA_minus_A0=mean[a]["OA"] - mean["A0"]["OA"],
                       path_ratio=mean[a]["path_len"] / mean["A0"]["path_len"])
    guard = abs(diag["D"]["OA_minus_A0"]) <= OA_TOL and PATH_LO <= diag["D"]["path_ratio"] <= PATH_HI
    out = dict(n=len(rows), mean=mean, g1=g1, ci1=[lo1, hi1], best=best, g2=g2, ci2=[lo2, hi2],
               P1=bool(g1 >= G1_MIN and lo1 > 0), P2=bool(g2 >= G2_MIN), guard=bool(guard), collapse=diag)
    if "E" in mean:
        out["D_minus_E"] = mean["D"]["AJ"] - mean["E"]["AJ"]
    return out


def decide(summ, gates, complete=True):
    """summ: {dataset: summarize(...)}; gates: {'G1': bool, ..., 'G8': bool}; complete: no budget stop and
    all sequences present (part of G7, reported as 'incomplete').

    Returns dict(decision, clause, reasons).
    """
    failed = sorted(g for g, ok in gates.items() if not ok)
    if not complete:
        return dict(decision="INCONCLUSIVE", clause="incomplete (budget stop or missing sequences; G7)",
                    reasons=["incomplete"] + [f"gate {g} failed" for g in failed])
    if failed:
        return dict(decision="INCONCLUSIVE", clause="invalid (gate failure: " + ", ".join(failed) + ")",
                    reasons=[f"gate {g} failed" for g in failed])
    for d in DATASETS:
        s = summ[d]
        if not all(isinstance(s[k], float) and math.isfinite(s[k]) for k in ("g1", "g2")):
            return dict(decision="INCONCLUSIVE", clause="invalid (non-finite summary)", reasons=["non-finite"])
    g1_fail = {d: summ[d]["g1"] < G1_MIN for d in DATASETS}
    g2_fail = {d: summ[d]["g2"] < G2_MIN for d in DATASETS}
    kill = []
    if all(g1_fail.values()):
        kill.append("g1_d < 5.0 on both datasets (D fails to beat CoTracker3 by 5 AJ on both)")
    if all(g2_fail.values()):
        kill.append("g2_d < 2.0 on both datasets (D fails to beat the better of B and C by 2 AJ on both)")
    if kill:
        return dict(decision="KILL", clause=" and ".join(kill), reasons=kill)
    p = {d: summ[d]["P1"] and summ[d]["P2"] for d in DATASETS}
    guard = {d: summ[d]["guard"] for d in DATASETS}
    if all(p.values()) and all(guard.values()):
        return dict(decision="GO", clause="P1 and P2 hold on both datasets and the no-collapse guard passes on both",
                    reasons=[])
    reasons = []
    if all(p.values()):
        bad = [d for d in DATASETS if not guard[d]]
        reasons.append("suspected collapse: AJ conditions met but no-collapse guard fails on " + ", ".join(bad))
    for d in DATASETS:
        s = summ[d]
        if s["g1"] >= G1_MIN and s["ci1"][0] <= 0:
            reasons.append(f"noise on {d}: g1 >= 5.0 but lo1 <= 0")
    for name, fail in (("g1_d < 5.0", g1_fail), ("g2_d < 2.0", g2_fail)):
        on = [d for d in DATASETS if fail[d]]
        if len(on) == 1:
            reasons.append(f"mixed: {name} on {on[0]} only")
    return dict(decision="INCONCLUSIVE", clause="; ".join(reasons), reasons=reasons)
