import torch

from ic012.windows import make_schedule, schedule_hash, window_length
from synth import make_batch


def test_window_length_capped_at_24():
    assert window_length(150) == 24 and window_length(25) == 24 and window_length(10) == 10


def test_schedule_deterministic_and_identical_for_arms():
    b = make_batch(T=150, N=60)
    a = make_schedule(b["query_points"], 150, 50, 256, seed=1003)
    c = make_schedule(b["query_points"], 150, 50, 256, seed=1003)
    assert schedule_hash(a) == schedule_hash(c)
    d = make_schedule(b["query_points"], 150, 50, 256, seed=1004)
    assert schedule_hash(a) != schedule_hash(d)


def test_schedule_queries_inside_window_and_grid_fill():
    T = 150
    b = make_batch(T=T, N=60)
    q = b["query_points"]
    q[0, :5, 0] = T  # never visible in view 0
    for p in make_schedule(q, T, 20, 256, seed=1000):
        s, W = p["start"], p["W"]
        assert W == 24 and 0 <= s <= T - W
        assert p["queries"].shape == (4, 256, 3)
        for v in range(4):
            idx = p["point_idx"][v]
            real = idx >= 0
            assert torch.all(p["queries"][v, real, 0] >= 0) and torch.all(p["queries"][v, real, 0] < W)
            assert torch.all(q[v, idx[real], 0] - s == p["queries"][v, real, 0])
            assert torch.all(p["queries"][v, ~real, 0] == 0)
            if v == 0:
                assert not any(int(i) in range(5) for i in idx[real])
        # the same benchmark point keeps the same index across views
        sets = [set(p["point_idx"][v][p["point_idx"][v] >= 0].tolist()) for v in range(4)]
        assert len(set().union(*sets)) <= 256


def test_schedule_caps_real_points_at_n():
    b = make_batch(T=30, N=400, occlude=False)
    p = make_schedule(b["query_points"], 30, 1, 128, seed=1)[0]
    assert (p["point_idx"] >= 0).sum(1).max() <= 128
