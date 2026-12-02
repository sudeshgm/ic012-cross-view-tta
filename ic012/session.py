"""Session orchestration (S0 smoke, S1 DexYCB, S2 Panoptic) with injected model, loader and metric.

Order inside a full session: load every sequence (torch.manual_seed(0) before each load), G1, G2,
A0 and B on every sequence, G3 (DexYCB) or G4 (Panoptic), then C, D (and D+tri) per sequence from
restored base weights, then optional arm E. Per-sequence JSON is rewritten as each unit finishes.
"""
import math
import os
import time
import traceback

import torch

from . import gates
from .adapt import adapt_sequence, adaptation_inputs, state_hash, weight_l2_diff
from .budget import Budget, BudgetStop
from .geometry import proj_matrices, posthoc_triangulation
from .io_utils import tensor_hash, write_json
from .metrics import evaluate, path_length
from .tracker import run_views
from .windows import make_schedule, schedule_hash

STEPS = 50
N_ADAPT = 256
SEED_BASE = 1000
SESSION_CAP_H = {"S0": 1.0, "S1": 4.5, "S2": 4.5}
SESSION_DATASET = {"S1": "dexycb", "S2": "panoptic"}


class Ctx:
    """Everything the session needs from the host."""

    def __init__(self, model, track, eval_batch, loaders, out_dir, log, budget, device="cpu",
                 scaler_factory=None, archive_checks=None, arm_e=None, steps=STEPS, n_adapt=N_ADAPT,
                 mem_reset=None, mem_peak=None):
        self.model, self.track, self.eval_batch, self.loaders = model, track, eval_batch, loaders
        self.out_dir, self.log, self.budget, self.device = out_dir, log, budget, device
        self.scaler_factory = scaler_factory or (lambda: None)
        self.archive_checks = archive_checks or {}
        self.arm_e, self.steps, self.n_adapt = arm_e, steps, n_adapt
        self.mem_reset = mem_reset or (lambda: None)
        self.mem_peak = mem_peak or (lambda: 0.0)
        self.base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.base_hash = state_hash(model)


def load_all(ctx, ds):
    """Load every sequence with torch.manual_seed(0) immediately before each load."""
    seqs = []
    for i in range(len(ctx.loaders[ds])):
        torch.manual_seed(0)
        b = ctx.loaders[ds][i]
        b["_index"] = i
        b["_query_hash"] = tensor_hash(b["query_points"])
        seqs.append(b)
    return seqs


def restore(ctx):
    ctx.model.load_state_dict(ctx.base_sd)
    ok = state_hash(ctx.model) == ctx.base_hash
    if not ok:
        raise RuntimeError("restored weights do not match the base hash")
    return ok


def seq_path(ctx, ds, i):
    return os.path.join(ctx.out_dir, f"results_{ds}_{i:02d}.json")


def eval_arm(ctx, b, tracks, vc):
    m = evaluate(ctx.eval_batch, b, tracks, vc)
    m["path_len"] = path_length(tracks, b["visibility"])
    return m


def run_gates_12(ctx, ds, seqs):
    g1s = [gates.g1_sequence(b) for b in seqs]
    g1 = gates.g1_dataset(ctx.archive_checks.get(ds, {}), g1s, ds)
    g2e = [gates.g2_sequence(b) for b in seqs]
    g2 = gates.g2_dataset(g2e) if g2e else dict(ok=False, chosen=None, w2c=None)
    g2["per_seq"] = g2e
    g1["per_seq"] = g1s
    return g1, g2


def run_a0_b(ctx, ds, b, P, rec):
    ctx.budget.check("A0")
    t0 = time.time()
    ctx.mem_reset()
    restore(ctx)
    ctx.model.eval()
    trA, vcA = run_views(ctx.track, b["video"], b["query_points"])
    rec["arms"]["A0"] = eval_arm(ctx, b, trA, vcA)
    rec["query_hash"]["A0"] = tensor_hash(b["query_points"])
    trB, nrep = posthoc_triangulation(trA, vcA, P)
    rec["arms"]["B"] = eval_arm(ctx, b, trB, vcA)
    rec["arms"]["B"]["n_replaced"] = nrep
    rec["query_hash"]["B"] = rec["query_hash"]["A0"]
    rec["seconds"]["A0_B"] = time.time() - t0
    rec["peak_mem_gb"]["A0_B"] = ctx.mem_peak()
    ctx.budget.record("A0", rec["seconds"]["A0_B"])


def run_adapted(ctx, ds, b, P, rec, kind, steps=None, n_adapt=None, do_eval=True):
    steps = ctx.steps if steps is None else steps
    n_adapt = ctx.n_adapt if n_adapt is None else n_adapt
    unit = f"arm_{kind}_{steps}_{n_adapt}"
    ctx.budget.check(unit)
    t0 = time.time()
    ctx.mem_reset()
    restore(ctx)
    inputs = adaptation_inputs(b)
    T = inputs["video"].shape[1]
    plans = make_schedule(inputs["query_points"], T, steps, n_adapt, SEED_BASE + b["_index"])
    ad = adapt_sequence(ctx.model, ctx.track, inputs, P, kind, plans, scaler=ctx.scaler_factory(),
                        budget=ctx.budget, log=ctx.log)
    ad["schedule_hash"] = schedule_hash(plans)
    ad["weight_l2_diff"] = weight_l2_diff(ctx.model, ctx.base_sd)
    ad["peak_mem_gb_adapt"] = ctx.mem_peak()
    if do_eval:
        ctx.model.eval()
        tr, vc = run_views(ctx.track, inputs["video"], inputs["query_points"])
        rec["arms"][kind] = eval_arm(ctx, b, tr, vc)
        rec["query_hash"][kind] = tensor_hash(inputs["query_points"])
        if kind == "D":
            trt, nrep = posthoc_triangulation(tr, vc, P)
            rec["arms"]["D_tri"] = eval_arm(ctx, b, trt, vc)
            rec["arms"]["D_tri"]["n_replaced"] = nrep
    ad["restore_hash_ok"] = restore(ctx)
    rec["adapt"][kind] = ad
    rec["seconds"][kind] = time.time() - t0
    rec["peak_mem_gb"][kind] = ctx.mem_peak()
    ctx.budget.record(unit, rec["seconds"][kind])
    return ad


def new_record(ds, b, w2c):
    return dict(dataset=ds, index=b["_index"], seq_name=b["seq_name"], T=int(b["video"].shape[1]),
                N=int(b["query_points"].shape[1]), V=int(b["video"].shape[0]), w2c=w2c, arms={}, adapt={},
                query_hash={}, seconds={}, peak_mem_gb={})


def run_full(ctx, session, meta):
    """S1 or S2. Returns status string; meta is filled in place."""
    ds = SESSION_DATASET[session]
    gates_out = {}
    meta["status"] = "RUNNING"
    t0 = time.time()
    seqs = load_all(ctx, ds)
    meta["load_s"] = time.time() - t0
    g1, g2 = run_gates_12(ctx, ds, seqs)
    gates_out.update(G1=g1, G2=g2)
    write_json(os.path.join(ctx.out_dir, f"results_gates_{ds}.json"), gates_out)
    if not (g1["ok"] and g2["ok"]):
        meta["status"] = "INVALID"
        meta["invalid_gate"] = "G1" if not g1["ok"] else "G2"
        return meta["status"]
    w2c = g2["w2c"]
    recs = []
    try:
        for b in seqs:
            P = proj_matrices(b["intrinsic"][:, 0], b["extrinsic"][:, 0], w2c)
            rec = new_record(ds, b, w2c)
            run_a0_b(ctx, ds, b, P, rec)
            write_json(seq_path(ctx, ds, b["_index"]), rec)
            recs.append(rec)
            ctx.log(f"{ds} {b['_index']} A0 {rec['arms']['A0']['AJ']:.2f} B {rec['arms']['B']['AJ']:.2f}")
        mean = lambda a, m: sum(r["arms"][a][m] for r in recs) / len(recs)
        if ds == "dexycb":
            g = gates.g3(mean("A0", "AJ"), mean("A0", "OA"), mean("B", "AJ"))
            gates_out["G3"] = g
        else:
            g = gates.g4(mean("A0", "AJ"))
            gates_out["G4"] = g
        write_json(os.path.join(ctx.out_dir, f"results_gates_{ds}.json"), gates_out)
        if not g["ok"]:
            meta["status"] = "INVALID"
            meta["invalid_gate"] = "G3" if ds == "dexycb" else "G4"
            return meta["status"]
        for b, rec in zip(seqs, recs):
            P = proj_matrices(b["intrinsic"][:, 0], b["extrinsic"][:, 0], w2c)
            for kind in ("C", "D"):
                run_adapted(ctx, ds, b, P, rec, kind)
                write_json(seq_path(ctx, ds, b["_index"]), rec)
            ctx.log(f"{ds} {b['_index']} C {rec['arms']['C']['AJ']:.2f} D {rec['arms']['D']['AJ']:.2f}")
    except BudgetStop as e:
        meta["status"] = "BUDGET_STOP"
        meta["budget_stop"] = str(e)
        return meta["status"]
    meta["status"] = "COMPLETE"
    if ctx.arm_e is not None:
        try:
            for b, rec in zip(seqs, recs):
                ctx.budget.check("E")
                t = time.time()
                tr, vc = ctx.arm_e(b)
                rec["arms"]["E"] = eval_arm(ctx, b, tr, vc)
                rec["query_hash"]["E"] = tensor_hash(b["query_points"])
                rec["seconds"]["E"] = time.time() - t
                ctx.budget.record("E", rec["seconds"]["E"])
                write_json(seq_path(ctx, ds, b["_index"]), rec)
            meta["arm_E"] = "run"
        except BudgetStop:
            meta["arm_E"] = "stopped by budget (outside the decision rule)"
        except Exception:
            meta["arm_E"] = "failed: " + traceback.format_exc()[-500:]
    else:
        meta["arm_E"] = "not run"
    return meta["status"]


def run_smoke(ctx, meta, smoke_steps=3):
    """S0: G1 and G2 on both datasets; A0 and B on all DexYCB sequences and G3; full-length A0 on
    Panoptic sequence 0; 3 steps of C and D at N = 256 and 1 step at N = 128 on sequence 0 of each dataset."""
    out = dict(datasets={})
    meta["status"] = "RUNNING"
    try:
        for ds in ("dexycb", "panoptic"):
            t0 = time.time()
            seqs = load_all(ctx, ds)
            load_s = time.time() - t0
            g1, g2 = run_gates_12(ctx, ds, seqs)
            d = dict(load_s=load_s, G1=g1, G2=g2, T=[int(b["video"].shape[1]) for b in seqs],
                     schedule_coverage=[schedule_coverage(b, ctx.steps, ctx.n_adapt) for b in seqs])
            out["datasets"][ds] = d
            write_json(os.path.join(ctx.out_dir, "results_smoke.json"), out)
            if not g2["ok"]:
                ctx.log(f"{ds}: G2 failed in smoke; adaptation timing uses the lower-error convention")
            w2c = g2["w2c"] if g2.get("w2c") is not None else True
            todo = seqs if ds == "dexycb" else seqs[:1]
            recs = []
            for b in todo:
                P = proj_matrices(b["intrinsic"][:, 0], b["extrinsic"][:, 0], w2c)
                rec = new_record(ds, b, w2c)
                run_a0_b(ctx, ds, b, P, rec)
                recs.append(rec)
            if ds == "dexycb":
                mean = lambda a, m: sum(r["arms"][a][m] for r in recs) / len(recs)
                d["G3"] = gates.g3(mean("A0", "AJ"), mean("A0", "OA"), mean("B", "AJ"))
            d["A0_B_seq_s"] = [r["seconds"]["A0_B"] for r in recs]
            d["A0_B_peak_mem_gb"] = [r["peak_mem_gb"]["A0_B"] for r in recs]
            d["records"] = recs
            b = seqs[0]
            P = proj_matrices(b["intrinsic"][:, 0], b["extrinsic"][:, 0], w2c)
            timing = {}
            for kind in ("C", "D"):
                rec = new_record(ds, b, w2c)
                ad = run_adapted(ctx, ds, b, P, rec, kind, steps=smoke_steps, n_adapt=256, do_eval=False)
                ad128 = run_adapted(ctx, ds, b, P, rec, kind, steps=1, n_adapt=128, do_eval=False)
                timing[kind] = dict(step_s_256=ad["step_seconds"], peak_mem_gb_256=ad["peak_mem_gb_adapt"],
                                    step_s_128=ad128["step_seconds"], peak_mem_gb_128=ad128["peak_mem_gb_adapt"],
                                    loss_curve=ad["loss_curve"], loss_finite=ad["loss_finite"],
                                    weight_l2_diff=ad["weight_l2_diff"], restore_hash_ok=ad["restore_hash_ok"],
                                    skipped_no_valid=ad["skipped_no_valid"])
            d["timing"] = timing
            d["dataset_s"] = time.time() - t0
            write_json(os.path.join(ctx.out_dir, "results_smoke.json"), out)
        out["projection"] = projection(out, meta.get("fetch_s", {}))
        write_json(os.path.join(ctx.out_dir, "results_smoke.json"), out)
        meta["status"] = "COMPLETE"
    except BudgetStop as e:
        meta["status"] = "BUDGET_STOP"
        meta["budget_stop"] = str(e)
    return meta["status"]


N_SEQ = {"dexycb": 10, "panoptic": 6}


def schedule_coverage(b, steps, n_adapt, min_real=8):
    """Queries-only statistics of the pre-registered step plans (no labels): how many benchmark points
    fall in the windows. Reported in the smoke output; it does not change any setting."""
    T = int(b["video"].shape[1])
    plans = make_schedule(b["query_points"], T, steps, n_adapt, SEED_BASE + b["_index"])
    real = [(p["point_idx"] >= 0).sum(1).tolist() for p in plans]
    shared = []
    for p in plans:
        ids = [set(p["point_idx"][v][p["point_idx"][v] >= 0].tolist()) for v in range(p["point_idx"].shape[0])]
        cnt = {}
        for s_ in ids:
            for i in s_:
                cnt[i] = cnt.get(i, 0) + 1
        shared.append(sum(1 for c in cnt.values() if c >= 3))
    return dict(seq=b["seq_name"], steps=steps, mean_real_per_view=sum(sum(r) for r in real) / (len(real) * len(real[0])),
                steps_all_views_ge_min=sum(all(x >= min_real for x in r) for r in real),
                steps_points_in_3plus_views_ge_min=sum(x >= min_real for x in shared),
                windows=[p["start"] for p in plans])


def _median(x):
    x = sorted(x)
    return x[len(x) // 2] if len(x) % 2 else 0.5 * (x[len(x) // 2 - 1] + x[len(x) // 2])


def session_hours(d, fetch_s, ds, S, N):
    """Projected hours of the full session for dataset ds (PREREG section 11, item reduction rule)."""
    t = d["timing"]
    key = "step_s_256" if N == 256 else "step_s_128"
    c = _median(t["C"][key][1:] or t["C"][key])
    dd = _median(t["D"][key][1:] or t["D"][key])
    infer = _median(d["A0_B_seq_s"])
    overhead = fetch_s.get(ds, 0.0) + d["load_s"]
    return (overhead + N_SEQ[ds] * (S * (c + dd) + 3 * infer)) / 3600.0


def projection(smoke, fetch_s):
    """Apply the reduction rule: largest S in (50, 40, 30, 20) with total <= 8.0 h; else S = 20, N = 128."""
    d = smoke["datasets"]
    rows = {}
    for S, N in ((50, 256), (40, 256), (30, 256), (20, 256), (20, 128)):
        h = {ds: session_hours(d[ds], fetch_s, ds, S, N) for ds in ("dexycb", "panoptic")}
        rows[f"S{S}_N{N}"] = dict(S=S, N=N, per_session_h=h, total_h=sum(h.values()))
    choice = None
    for k in ("S50_N256", "S40_N256", "S30_N256", "S20_N256"):
        if rows[k]["total_h"] <= 8.0:
            choice = k
            break
    if choice is None:
        choice = "S20_N128"
    rows["choice"] = choice
    rows["choice_total_h"] = rows[choice]["total_h"]
    rows["choice_within_8h"] = rows[choice]["total_h"] <= 8.0
    return rows
