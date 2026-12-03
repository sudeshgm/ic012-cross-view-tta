"""End-to-end session logic on CPU with a fake tracker, synthetic data and a fake metric."""
import json
import os

import pytest
import torch

from ic012 import gates, session
from ic012.budget import Budget, BudgetStop
from ic012.collect import evaluate
from ic012.decision import decide
from ic012.io_utils import write_json, write_sha256sums
from ic012.tracker import Tracker
from synth import make_batch, GraphCountingModel, fake_eval_batch


class Loader:
    def __init__(self, n, T, seed0=0, w2c_store=True, scramble_cams=False):
        self.n, self.T, self.seed0, self.w2c_store, self.scramble = n, T, seed0, w2c_store, scramble_cams

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        b = make_batch(T=self.T, N=200, n_points=120, seed=self.seed0 + i, w2c_store=self.w2c_store,
                       spread_queries=True)
        b.pop("_uv")
        if self.scramble:
            g = torch.Generator().manual_seed(5)
            b["extrinsic"][..., :3, 3] += torch.randn(4, 1, 3, generator=g)[:, :, :]
        return b


@pytest.fixture(autouse=True)
def small_counts(monkeypatch):
    monkeypatch.setattr(gates, "EXPECTED_SEQS", {"dexycb": 2, "panoptic": 2})
    monkeypatch.setattr(session, "N_SEQ", {"dexycb": 2, "panoptic": 2})


def make_ctx(out, loaders, ev=None, cap_s=1e9, clock=None, steps=2, model=None):
    model = model or GraphCountingModel()
    arch = {d: dict(size=gates.ARCHIVES[d][1], sha256=gates.ARCHIVES[d][2]) for d in ("dexycb", "panoptic")}
    b = Budget(cap_s, clock=clock) if clock else Budget(cap_s)
    return session.Ctx(model=model, track=Tracker(model, "cpu", in_hw=(32, 32)), eval_batch=ev or fake_eval_batch(),
                       loaders=loaders, out_dir=str(out), log=lambda *a: None, budget=b, archive_checks=arch,
                       steps=steps, n_adapt=32)


def finish(out, meta):
    meta.update(pins=dict(gates.PINS), pins_verified={k: gates.PINS[k] for k in ("mvtap_commit", "cotracker_commit")},
                weights_sha256="w", torch="t", cuda="c", gpu="g", wall_h=0.01)
    write_json(os.path.join(out, "run_meta.json"), meta)
    write_sha256sums(str(out))


def test_queries_reproducible_with_seed_zero():
    ctx = make_ctx("/nonexistent", {"dexycb": Loader(2, 26)})
    a = [b["_query_hash"] for b in session.load_all(ctx, "dexycb")]
    torch.manual_seed(123)
    c = [b["_query_hash"] for b in session.load_all(ctx, "dexycb")]
    assert a == c


def run_both(tmp_path, ev=None):
    dirs = {}
    for s, ds, T in (("S1", "dexycb", 26), ("S2", "panoptic", 40)):
        out = tmp_path / s
        out.mkdir()
        ctx = make_ctx(out, {ds: Loader(2, T)}, ev=ev)
        meta = {}
        st = session.run_full(ctx, s, meta)
        finish(out, meta)
        dirs[ds] = str(out)
    return dirs, st


def test_full_sessions_complete_and_decision_from_files(tmp_path):
    dirs, st = run_both(tmp_path)
    assert st == "COMPLETE"
    rec = json.load(open(os.path.join(dirs["dexycb"], "results_dexycb_00.json")))
    assert set(rec["arms"]) >= {"A0", "B", "C", "D", "D_tri"}
    for k in ("C", "D"):
        ad = rec["adapt"][k]
        assert ad["restore_hash_ok"] and ad["weight_l2_diff"] > 0 and ad["loss_finite"] and ad["steps"] == 2
    assert rec["adapt"]["C"]["schedule_hash"] == rec["adapt"]["D"]["schedule_hash"]
    assert len(set(rec["query_hash"].values())) == 1
    r = evaluate(dirs)
    assert all(r["gates"].values()), r["gates"]
    # constant fake metric: D == A0 -> KILL on both clauses
    assert r["decision"]["decision"] == "KILL"


def test_tampered_output_fails_g7(tmp_path):
    dirs, _ = run_both(tmp_path)
    p = os.path.join(dirs["panoptic"], "results_panoptic_01.json")
    rec = json.load(open(p))
    rec["arms"]["D"]["AJ"] = 99.0
    json.dump(rec, open(p, "w"))
    r = evaluate(dirs)
    assert not r["gates"]["G7"] and r["decision"]["decision"] == "INCONCLUSIVE"


def test_g3_failure_stops_before_adaptation(tmp_path):
    model = GraphCountingModel()
    ctx = make_ctx(tmp_path, {"dexycb": Loader(2, 26)}, ev=fake_eval_batch(aj=0.2), model=model)
    meta = {}
    assert session.run_full(ctx, "S1", meta) == "INVALID" and meta["invalid_gate"] == "G3"
    assert model.grad_calls == 0
    rec = json.load(open(tmp_path / "results_dexycb_00.json"))
    assert "C" not in rec["arms"] and "D" not in rec["arms"]


def test_g2_failure_stops_before_any_arm(tmp_path):
    ctx = make_ctx(tmp_path, {"dexycb": Loader(2, 26, scramble_cams=True)})
    meta = {}
    assert session.run_full(ctx, "S1", meta) == "INVALID" and meta["invalid_gate"] == "G2"
    assert not os.path.exists(tmp_path / "results_dexycb_00.json")


def test_g1_failure_wrong_count(tmp_path, monkeypatch):
    monkeypatch.setattr(gates, "EXPECTED_SEQS", {"dexycb": 3, "panoptic": 2})
    ctx = make_ctx(tmp_path, {"dexycb": Loader(2, 26)})
    meta = {}
    assert session.run_full(ctx, "S1", meta) == "INVALID" and meta["invalid_gate"] == "G1"


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


def test_budget_stop_ends_inconclusive(tmp_path):
    for s, ds, T in (("S1", "dexycb", 26), ("S2", "panoptic", 40)):
        out = tmp_path / s
        out.mkdir()
        ctx = make_ctx(out, {ds: Loader(2, T)}, cap_s=40.0, clock=FakeClock(), steps=50)
        meta = {}
        st = session.run_full(ctx, s, meta)
        finish(out, meta)
        if s == "S1":
            assert st == "BUDGET_STOP" and "budget stop" in meta["budget_stop"]
    r = evaluate({"dexycb": str(tmp_path / "S1"), "panoptic": str(tmp_path / "S2")})
    assert r["decision"]["decision"] == "INCONCLUSIVE" and "incomplete" in r["decision"]["clause"]
    assert not r["gates"]["G7"]


def test_budget_check_uses_longest_unit():
    c = FakeClock()
    b = Budget(10.0, clock=c)
    b.record("x", 5.0)
    b.check("x")
    with pytest.raises(BudgetStop):
        for _ in range(10):
            b.check("x")


def test_smoke_and_projection(tmp_path):
    ctx = make_ctx(tmp_path, {"dexycb": Loader(2, 26), "panoptic": Loader(1, 40)})
    meta = {"fetch_s": {"dexycb": 100.0, "panoptic": 600.0}}
    assert session.run_smoke(ctx, meta) == "COMPLETE"
    sm = json.load(open(tmp_path / "results_smoke.json"))
    assert "G3" in sm["datasets"]["dexycb"] and len(sm["datasets"]["dexycb"]["timing"]["C"]["step_s_256"]) == 12
    assert len(sm["datasets"]["panoptic"]["timing"]["D"]["step_s_128"]) == 1
    assert sm["projection"]["choice"] == "S50_N256"
    assert len(sm["datasets"]["dexycb"]["scale_probe"]["C"]) == len(session.SCALE_LADDER)
    t = sm["datasets"]["panoptic"]["timing"]["D"]
    assert t["updated_steps"] + t["skipped_nonfinite_grad"] + t["skipped_no_valid"] == 12 and len(t["scale_trace"]) == 12
    assert len(sm["datasets"]["panoptic"]["schedule_coverage"]) == 1 and "G4" in sm["datasets"]["panoptic"]
    cov = sm["datasets"]["dexycb"]["schedule_coverage"]
    assert len(cov) == 2 and all(c["steps"] == 2 for c in cov)


def _smoke(c, d=None, a=10.0):
    d = c if d is None else d
    return dict(timing=dict(C=dict(step_s_256=[c] * 3, step_s_128=[c / 2]), D=dict(step_s_256=[d] * 3, step_s_128=[d / 2])),
                A0_B_seq_s=[a], load_s=0.0)


def _proj(monkeypatch, dex, pan):
    monkeypatch.setattr(session, "N_SEQ", {"dexycb": 10, "panoptic": 6})
    return session.projection({"datasets": {"dexycb": dex, "panoptic": pan}}, {})


@pytest.mark.parametrize("step,choice", [(10.0, "S50_N256"), (19.0, "S40_N256"), (25.0, "S30_N256"),
                                         (35.0, "S20_N256"), (60.0, "S20_N128")])
def test_reduction_rule_total(monkeypatch, step, choice):
    p = _proj(monkeypatch, _smoke(step), _smoke(step))
    assert p["choice"] == choice


def test_reduction_rule_single_session_over_4_5_h_reduces_even_if_total_ok(monkeypatch):
    p = _proj(monkeypatch, _smoke(17.0), _smoke(1.0))  # DexYCB alone ~4.7 h at S = 50, total far below 8 h
    r50 = p["S50_N256"]
    assert r50["total_h"] < 8.0 and r50["per_session_h"]["dexycb"] > 4.5 and not r50["within_limits"]
    assert p["choice"] == "S40_N256" and p["S40_N256"]["per_session_h"]["dexycb"] <= 4.5


def test_reduction_rule_panoptic_session_over_limit(monkeypatch):
    p = _proj(monkeypatch, _smoke(1.0), _smoke(30.0))  # Panoptic alone ~5 h at S = 50
    assert p["S50_N256"]["per_session_h"]["panoptic"] > 4.5 and p["S50_N256"]["total_h"] < 8.0
    assert p["choice"] != "S50_N256"


def test_reduction_rule_total_over_8_h_with_sessions_ok(monkeypatch):
    p = _proj(monkeypatch, _smoke(15.0), _smoke(26.0))
    r = p["S50_N256"]
    assert max(r["per_session_h"].values()) <= 4.5 and r["total_h"] > 8.0 and not r["within_limits"]
    assert p["choice"] == "S40_N256" and p["choice_within_limits"]


def test_reduction_rule_boundaries_are_inclusive(monkeypatch):
    # dexycb: 10 * (50 * 2c + 3 * 10) / 3600 = 4.5 h exactly
    c = (4.5 * 3600 / 10 - 30) / 100
    p = _proj(monkeypatch, _smoke(c), _smoke(0.0))
    assert abs(p["S50_N256"]["per_session_h"]["dexycb"] - 4.5) < 1e-9 and p["choice"] == "S50_N256"


def test_nothing_fits_falls_back_to_s20_n128_and_flags(monkeypatch):
    p = _proj(monkeypatch, _smoke(500.0), _smoke(500.0))
    assert p["choice"] == "S20_N128" and not p["choice_within_limits"]


def test_addendum_allows_only_listed_reduction():
    txt = "A1 text mentions steps 40, 30, 20 and S = 40 in prose\nREDUCTION: S = 30, N = 256\n"
    assert session.addendum_allows(txt, 50, 256)
    assert session.addendum_allows(txt, 30, 256)
    assert not session.addendum_allows(txt, 40, 256)
    assert not session.addendum_allows(txt, 30, 128)
    assert not session.addendum_allows("", 20, 128)


def test_a1_addendum_in_repo_has_no_reduction_line_yet():
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    txt = open(os.path.join(root, "PREREG_ADDENDA.md")).read()
    assert "A1 (2 December 2026)" in txt
    assert not any(l.startswith("REDUCTION:") for l in txt.splitlines())


def test_coverage_is_reported_per_sequence_and_g1_selection_recorded(tmp_path):
    ctx = make_ctx(tmp_path, {"dexycb": Loader(2, 26)})
    ctx.selections = {"dexycb": gates.select_sequences("dexycb", ["a", "b"])}
    ctx.selections["dexycb"]["selected"] = ["synth0", "synth1"]
    meta = {}
    session.run_full(ctx, "S1", meta)
    for i in range(2):
        rec = json.load(open(tmp_path / f"results_dexycb_{i:02d}.json"))
        cov = rec["schedule_coverage"]
        assert cov["steps"] == 2 and len(cov["windows"]) == 2
        assert cov["mean_slots_benchmark_in_window"] + cov["mean_slots_from_a0"] + cov["mean_slots_grid_filler"] == pytest.approx(32)
    g = json.load(open(tmp_path / "results_gates_dexycb.json"))["G1"]
    assert g["loader_ids"] == ["synth0", "synth1"] and g["selection"]["selected"] == ["synth0", "synth1"]
