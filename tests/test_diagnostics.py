import json
import os

import numpy as np
import pytest
import torch

from ic012 import diagnostics, session
from ic012.adapt import adapt_sequence, adaptation_inputs
from ic012.geometry import proj_matrices
from ic012.tracker import Tracker
from ic012.windows import make_schedule
from synth import make_batch, GraphCountingModel, fake_eval_batch
from test_session import make_ctx, Loader


class FakeScaler:
    """Mimics GradScaler: skips the step while the scale is above `ok_below` and halves the scale on a skip."""

    def __init__(self, init_scale=65536.0, ok_below=1024.0):
        self.s, self.ok_below, self.unscaled = float(init_scale), ok_below, False

    def scale(self, x):
        return x * self.s

    def unscale_(self, opt):
        for g in opt.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    p.grad /= self.s
        self.unscaled = True

    def step(self, opt):
        self.skip = self.s > self.ok_below
        if not self.skip:
            if not self.unscaled:
                for g in opt.param_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            p.grad /= self.s
            opt.step()
        self.unscaled = False

    def update(self):
        if self.skip:
            self.s /= 2

    def get_scale(self):
        return self.s


def _inputs(T=30):
    b = make_batch(T=T, N=120, size=64, spread_queries=True)
    inp = adaptation_inputs(b)
    P = proj_matrices(inp["intrinsic"][:, 0], inp["extrinsic"][:, 0], True)
    return b, inp, P


@pytest.mark.parametrize("kind", ["C", "D"])
def test_adapt_records_skips_and_scale_trace(kind):
    b, inp, P = _inputs()
    model = GraphCountingModel()
    track = Tracker(model, "cpu", in_hw=(32, 32))
    plans = make_schedule(inp["query_points"], 30, 12, 32, 1000, b["_uv"].float(), size=64)
    r = adapt_sequence(model, track, inp, P, kind, plans, scaler=FakeScaler())
    assert r["skipped_nonfinite_grad"] == 6 and r["updated_steps"] == 6
    assert r["scale_trace"][0] == 32768.0 and r["scale_trace"][5] == 1024.0 and r["scale_trace"][-1] == 1024.0
    assert float(model.w.detach().abs().sum()) > 0  # updates happened once the scale was low enough


def test_all_steps_skipped_leaves_weights_unchanged():
    b, inp, P = _inputs()
    model = GraphCountingModel()
    track = Tracker(model, "cpu", in_hw=(32, 32))
    plans = make_schedule(inp["query_points"], 30, 3, 32, 1000, b["_uv"].float(), size=64)
    r = adapt_sequence(model, track, inp, P, "D", plans, scaler=FakeScaler())
    assert r["updated_steps"] == 0 and float(model.w.detach().abs().sum()) == 0.0


def test_scale_probe_finds_the_scale_that_updates(tmp_path):
    loaders = {"dexycb": Loader(1, 26)}
    ctx = make_ctx(tmp_path, loaders)
    ctx.scaler_factory = lambda init_scale=None: FakeScaler(65536.0 if init_scale is None else init_scale)
    b = session.load_all(ctx, "dexycb")[0]
    P = proj_matrices(b["intrinsic"][:, 0], b["extrinsic"][:, 0], True)
    rec = session.new_record("dexycb", b, True)
    session.run_a0_b(ctx, "dexycb", b, P, rec)
    for kind in ("C", "D"):
        res = diagnostics.scale_probe(ctx, b, P, kind, (4096.0, 256.0, 1.0))
        assert [r["skipped"] for r in res] == [True, False, False]
        assert res[0]["weight_l2_diff"] == 0.0 and res[1]["weight_l2_diff"] > 0
        assert res[1]["grad_norm_unscaled"] is not None and np.isfinite(res[1]["grad_norm_unscaled"])
    assert session.state_hash(ctx.model) == ctx.base_hash if hasattr(session, "state_hash") else True


def test_scaler_init_scale_needs_addendum_line():
    assert session.scaler_allowed("", 65536.0)
    assert not session.scaler_allowed("", 1024.0)
    assert session.scaler_allowed("x\nSCALER: init_scale = 1024\n", 1024.0)
    assert not session.scaler_allowed("SCALER: init_scale = 1024\n", 512.0)
    assert not session.scaler_allowed("text SCALER: init_scale = 1024 in prose", 1024.0)


def _write_dexycb_npz(path, V=4, T=6, n_hand=10, n_dyn=8, n_static=12, seed=0):
    g = np.random.default_rng(seed)
    N = n_hand + n_dyn + n_static
    ids = np.array([1] * n_hand + [2] * n_dyn + [3] * n_static)
    t3 = np.zeros((T, N, 3))
    t3[:, :n_hand] = g.normal(size=(T, n_hand, 3)) * 0.05
    t3[:, n_hand:n_hand + n_dyn] = np.cumsum(g.normal(size=(T, 1, 3)) * 0.01, axis=0) + 1.0
    vis = g.random((V, T, N)) > 0.2
    np.savez(path, tracks_3d=t3, object_ids=ids, object_id_to_name=np.array({1: "mano-right-hand", 2: "ycb_a", 3: "ycb_b"}, dtype=object),
             tracks_2d=g.random((V, T, N, 2)) * 256, tracks_2d_z=g.random((V, T, N)), tracks_2d_visibilities=vis)
    return N, vis


def test_dexycb_classes_follow_the_loader_rule(tmp_path):
    p = tmp_path / "tracks_3d.npz"
    _write_dexycb_npz(p)
    cls, info = diagnostics.dexycb_classes(str(p))
    assert (cls[:10] == 0).all() and (cls[10:18] == 1).all() and (cls[18:] == 2).all()
    assert info["per_class"] == {"hand": 10, "moving_object": 8, "static_object": 12}
    assert info["keys"]["tracks_2d"] == [4, 6, 30, 2]


def test_breakdown_reproduces_the_loader_draw_and_slices_classes(tmp_path):
    p = tmp_path / "tracks_3d.npz"
    N, vis = _write_dexycb_npz(p)
    torch.manual_seed(0)
    sel = torch.randperm(N)[:20]  # what the loader does with num_points = 20
    assert torch.equal(diagnostics.drawn_indices(N, 20), sel)
    V, T = vis.shape[:2]
    b = dict(video=torch.zeros(V, T, 3, 8, 8), trajectory=torch.zeros(V, T, 20, 2),
             visibility=torch.from_numpy(vis[:, :, sel.numpy()]), query_points=torch.zeros(V, 20, 3))
    a0 = (torch.zeros(V, T, 20, 2), torch.ones(V, T, 20))
    out = diagnostics.dexycb_breakdown(fake_eval_batch(), b, str(p), a0, a0[0], num_points=20)
    assert out["draw_reproduced"] and sum(out["drawn_per_class"].values()) == 20
    assert out["dynamic"]["n"] == out["drawn_per_class"]["hand"] + out["drawn_per_class"]["moving_object"]
    assert out["all"]["n"] == 20 and set(out["all"]["A0"]) == {"AJ", "delta_avg", "OA"}
    b["visibility"] = ~b["visibility"]  # a draw that does not match is reported, not used
    assert not diagnostics.dexycb_breakdown(fake_eval_batch(), b, str(p), a0, a0[0], num_points=20)["draw_reproduced"]


def test_diagnostics_module_is_not_used_by_adaptation_code():
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ic012")
    for fn in ("adapt.py", "losses.py", "windows.py", "tracker.py", "geometry.py"):
        assert "diagnostics" not in open(os.path.join(root, fn)).read()
