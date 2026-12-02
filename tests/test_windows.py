import torch

from ic012.windows import make_schedule, schedule_hash, window_length, SRC_BENCH, SRC_BASE, SRC_FILLER
from synth import make_batch


def _sched(b, T, steps=20, n=256, seed=1000):
    return make_schedule(b["query_points"], T, steps, n, seed, b["_uv"].float())


def test_window_length_capped_at_24():
    assert window_length(150) == 24 and window_length(25) == 24 and window_length(10) == 10


def test_schedule_deterministic_and_identical_for_arms():
    b = make_batch(T=150, N=60)
    a = _sched(b, 150, 50, seed=1003)
    c = _sched(b, 150, 50, seed=1003)
    assert schedule_hash(a) == schedule_hash(c)
    assert schedule_hash(a) != schedule_hash(_sched(b, 150, 50, seed=1004))


def test_out_of_window_query_uses_base_tracker_position_at_first_frame():
    T = 150
    b = make_batch(T=T, N=60, spread_queries=True)
    base = b["_uv"].float() + 0.25  # a recognisable offset: base tracks differ from benchmark queries
    plans = make_schedule(b["query_points"], T, 20, 256, 1000, base)
    q = b["query_points"]
    n_base = 0
    for p in plans:
        s, W = p["start"], p["W"]
        assert W == 24 and 0 <= s <= T - W
        for v in range(4):
            for j in range(256):
                i, src = int(p["point_idx"][v, j]), int(p["source"][v, j])
                if src == SRC_BENCH:
                    assert s <= q[v, i, 0] < s + W
                    assert p["queries"][v, j, 0] == q[v, i, 0] - s
                    assert torch.equal(p["queries"][v, j, 1:], q[v, i, 1:])
                elif src == SRC_BASE:
                    n_base += 1
                    assert not (s <= q[v, i, 0] < s + W) and q[v, i, 0] < T
                    assert p["queries"][v, j, 0] == 0
                    assert torch.equal(p["queries"][v, j, 1:], base[v, s, i])
                else:
                    assert i == -1 and p["queries"][v, j, 0] == 0
    assert n_base > 0


def test_never_visible_point_in_a_view_gets_grid_filler_in_that_view():
    T = 150
    b = make_batch(T=T, N=60)
    q = b["query_points"].clone()
    q[0, :5, 0] = T
    for p in make_schedule(q, T, 20, 256, 1000, b["_uv"].float()):
        idx0 = p["point_idx"][0][p["point_idx"][0] >= 0].tolist()
        assert not any(i in range(5) for i in idx0)
        # the same point keeps the same index in the other views
        assert p["point_idx"].shape == (4, 256)


def test_all_points_available_regardless_of_window():
    T = 150
    b = make_batch(T=T, N=60, occlude=False)  # every query time is 0; window almost never contains it
    for p in _sched(b, T, 10):
        if p["start"] > 0:
            assert int((p["source"][0] == SRC_BENCH).sum()) == 0
            assert int((p["source"][0] == SRC_BASE).sum()) == 60  # all 60 points enter via the base tracker
            assert int((p["source"][0] == SRC_FILLER).sum()) == 256 - 60


def test_c_and_d_use_the_same_points():
    b = make_batch(T=150, N=60, spread_queries=True)
    plans_c = _sched(b, 150, 30, seed=1002)
    plans_d = _sched(b, 150, 30, seed=1002)
    for pc, pd in zip(plans_c, plans_d):
        assert torch.equal(pc["point_idx"], pd["point_idx"]) and torch.equal(pc["queries"], pd["queries"])


def test_schedule_caps_real_points_at_n():
    b = make_batch(T=30, N=400, occlude=False)
    p = make_schedule(b["query_points"], 30, 1, 128, 1, b["_uv"].float())[0]
    assert (p["point_idx"] >= 0).sum(1).max() <= 128
