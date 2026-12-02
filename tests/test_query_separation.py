"""G5: the adaptation code never reads ground-truth tracks or visibility."""
import ast
import os

import torch

from ic012.adapt import adapt_sequence, adaptation_inputs, ALLOWED_KEYS
from ic012.geometry import proj_matrices
from ic012.tracker import Tracker
from ic012.windows import make_schedule
from synth import make_batch, GraphCountingModel

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ic012")
ADAPT_MODULES = ("adapt.py", "losses.py", "windows.py", "tracker.py", "geometry.py")
FORBIDDEN = ("trajectory", "visibility")


def test_static_no_ground_truth_names_in_adaptation_code():
    for fn in ADAPT_MODULES:
        src = open(os.path.join(PKG, fn)).read()
        for word in FORBIDDEN:
            assert word not in src, f"{word} appears in {fn}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not any(m in node.module for m in ("gates", "metrics", "session", "decision")), fn


def test_allowed_keys():
    assert set(ALLOWED_KEYS) == {"video", "query_points", "intrinsic", "extrinsic", "seq_name"}


class Poisoned(dict):
    def __getitem__(self, k):
        if k in FORBIDDEN:
            raise AssertionError(f"adaptation read {k}")
        return super().__getitem__(k)


def _run(batch, kind):
    base = torch.zeros(4, batch["video"].shape[1], batch["query_points"].shape[1], 2)
    model = GraphCountingModel()
    track = Tracker(model, "cpu", in_hw=(32, 32))
    inputs = adaptation_inputs(batch)
    T = inputs["video"].shape[1]
    P = proj_matrices(inputs["intrinsic"][:, 0], inputs["extrinsic"][:, 0], True)
    plans = make_schedule(inputs["query_points"], T, 2, 32, seed=1000, base_tracks=base)
    return adapt_sequence(model, track, inputs, P, kind, plans)


def test_adaptation_runs_without_ground_truth_keys():
    b = make_batch(T=30, N=40)
    for k in ("trajectory", "visibility", "_uv"):
        b.pop(k)
    for kind in ("C", "D"):
        r = _run(b, kind)
        assert r["steps"] == 2 and r["loss_finite"]


def test_adaptation_never_touches_ground_truth_keys():
    b = Poisoned(make_batch(T=30, N=40))
    for kind in ("C", "D"):
        _run(b, kind)
    assert set(adaptation_inputs(b)) <= set(ALLOWED_KEYS)
