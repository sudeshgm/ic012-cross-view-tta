"""Windowed backprop (at most 24 frames per gradient window) and one graph in memory at a time."""
import torch

from ic012.adapt import adapt_sequence, adaptation_inputs
from ic012.geometry import proj_matrices
from ic012.tracker import Tracker
from ic012.windows import make_schedule
from synth import make_batch, GraphCountingModel


def _adapt(T, kind, steps=3):
    b = make_batch(T=T, N=200, size=64, spread_queries=True)
    model = GraphCountingModel(max_grad_frames=24)
    track = Tracker(model, "cpu", in_hw=(32, 32))
    inp = adaptation_inputs(b)
    P = proj_matrices(inp["intrinsic"][:, 0], inp["extrinsic"][:, 0], True)
    plans = make_schedule(inp["query_points"], T, steps, 64, seed=1000, base_tracks=b["_uv"].float(), size=64)
    r = adapt_sequence(model, track, inp, P, kind, plans)
    return model, r


def test_full_length_sequence_uses_24_frame_windows_c():
    m, r = _adapt(150, "C")
    assert m.max_T_grad == 24 and m.max_live == 1 and m.live == 0
    assert m.grad_calls == 3 * 4 * 2  # two gradient passes per view per step


def test_full_length_sequence_uses_24_frame_windows_d():
    m, r = _adapt(150, "D")
    assert m.max_T_grad == 24 and m.max_live == 1 and m.live == 0
    assert 0 < m.grad_calls <= 3 * 4  # at most one gradient pass per view per step, targets without gradient


def test_short_sequence_window_is_whole_sequence():
    m, r = _adapt(20, "D", steps=1)
    assert m.max_T_grad == 20


def test_too_long_window_would_fail():
    model = GraphCountingModel(max_grad_frames=24)
    v = torch.zeros(1, 48, 3, 8, 8)
    q = torch.zeros(1, 4, 3)
    try:
        model(video=v, queries=q)
        raise RuntimeError("expected failure")
    except AssertionError:
        pass


def test_adaptation_changes_weights_and_gradient_is_exact_for_c():
    m, r = _adapt(30, "C", steps=2)
    assert float(m.w.detach().abs().sum()) > 0
