import torch

from ic012.geometry import proj_matrices
from ic012.losses import step_c, step_d, d_targets
from ic012.windows import make_schedule
from synth import make_batch, GTTracker


def _setup(T=24, noise_view=None):
    b = make_batch(T=T, N=40, occlude=False)
    P = proj_matrices(b["intrinsic"][:, 0], b["extrinsic"][:, 0], True)
    plan = make_schedule(b["query_points"], T, 1, 64, seed=1000, base_tracks=b["trajectory"])[0]
    s, W = plan["start"], plan["W"]
    vids = b["video"][:, s:s + W]
    tracker = GTTracker(b["trajectory"], noise_view=noise_view)
    return b, P, plan, vids, tracker


def test_loss_d_zero_for_consistent_tracks():
    b, P, plan, vids, tr = _setup()
    r = step_d(tr, vids, plan, P, lambda l: l.backward())
    assert r["loss"] is not None and r["n_views"] == 4
    assert r["loss"] < 1e-6
    assert float(tr.offset.grad.abs().sum()) < 1e-4


def test_loss_d_positive_for_inconsistent_tracks():
    b, P, plan, vids, tr = _setup(noise_view=0)
    r = step_d(tr, vids, plan, P, lambda l: l.backward())
    assert r["loss"] > 0.1
    assert float(tr.offset.grad.abs().sum()) > 0


def test_loss_d_skips_view_with_too_few_valid_points():
    b, P, plan, vids, tr = _setup()
    with torch.no_grad():
        trs, vcs = zip(*[tr(vids[v], plan["queries"][v]) for v in range(4)])
    trs, vcs = torch.stack(trs), torch.stack(vcs)
    vcs[2] = 0.0  # view 2 never confident
    tg = d_targets(trs, vcs, plan["point_idx"], P)
    assert tg[2] is None and all(tg[v] is not None for v in (0, 1, 3))
    vcs[:] = 0.0
    vcs[:, 0, :1] = 1.0  # one point-frame only: fewer than 8 valid
    assert all(t is None for t in d_targets(trs, vcs, plan["point_idx"], P))


def test_loss_d_grid_fillers_never_matched():
    b, P, plan, vids, tr = _setup()
    with torch.no_grad():
        trs, vcs = zip(*[tr(vids[v], plan["queries"][v]) for v in range(4)])
    vcs = torch.ones(4, plan["W"], plan["queries"].shape[1])
    tg = d_targets(torch.stack(trs), vcs, plan["point_idx"], P)
    for v in range(4):
        mask, _ = tg[v]
        assert not mask[:, plan["point_idx"][v] < 0].any()


def test_loss_c_zero_for_cycle_consistent_tracker():
    b, P, plan, vids, tr = _setup()
    r = step_c(tr, vids, plan, lambda l: l.backward())
    assert r["loss"] is not None and r["loss"] < 1e-6


def test_loss_c_positive_when_backward_track_drifts():
    b, P, plan, vids, tr = _setup()

    class Drift(GTTracker):
        def __call__(self, video, queries):
            t, v = super().__call__(video, queries)
            code = video[:, 0, 0, 0].round().long()
            if int(code[0] % 1000) > int(code[-1] % 1000):  # time-reversed window
                t = t + 2.0
            return t, v
    d = Drift(b["trajectory"])
    r = step_c(d, vids, plan, lambda l: l.backward())
    assert r["loss"] > 0.5
    assert float(d.offset.grad.abs().sum()) > 0
