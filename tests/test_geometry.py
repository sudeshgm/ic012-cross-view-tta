import torch

from ic012 import gates
from ic012.geometry import proj_matrices, triangulate, project, posthoc_triangulation
from synth import cameras, scene_points, make_batch


def _roundtrip(w2c_store):
    K, E = cameras(4)
    Est = E if w2c_store else torch.linalg.inv(E)
    P = proj_matrices(K, Est, w2c_store)
    X = scene_points(50, 1)[0]
    uv = project(P, X)
    Xr = triangulate(P, uv, torch.ones(4, 50, dtype=torch.float64))
    assert torch.allclose(Xr, X, atol=1e-8)
    assert torch.allclose(project(P, Xr), uv, atol=1e-6)


def test_roundtrip_world_to_camera():
    _roundtrip(True)


def test_roundtrip_camera_to_world():
    _roundtrip(False)


def test_weighted_dlt_ignores_zero_weight_view():
    K, E = cameras(4)
    P = proj_matrices(K, E, True)
    X = scene_points(20, 1)[0]
    uv = project(P, X)
    uv[3] += 50.0  # corrupt view 3
    w = torch.ones(4, 20, dtype=torch.float64)
    w[3] = 0
    assert torch.allclose(triangulate(P, uv, w), X, atol=1e-8)
    assert not torch.allclose(triangulate(P, uv, torch.ones_like(w)), X, atol=1e-3)


def test_posthoc_triangulation_min_two_confident_views():
    b = make_batch(T=5, N=10, occlude=False)
    P = proj_matrices(b["intrinsic"][:, 0], b["extrinsic"][:, 0], True)
    tr = b["trajectory"].clone()
    noisy = tr + 2.0
    vc = torch.full(tr.shape[:3], 0.9)
    vc[1:, :, 0] = 0.1  # point 0: only one confident view -> unchanged
    out, n = posthoc_triangulation(noisy, vc, P)
    assert torch.equal(out[:, :, 0], noisy[:, :, 0])
    assert n == 5 * 9
    vc2 = torch.full(tr.shape[:3], 0.9)
    out2, _ = posthoc_triangulation(tr, vc2, P)
    assert torch.allclose(out2, tr, atol=1e-3)


def test_camera_check_picks_convention_both_ways():
    for store in (True, False):
        b = make_batch(T=6, N=30, w2c_store=store)
        e = gates.g2_sequence(b)
        good, bad = ("w2c", "c2w") if store else ("c2w", "w2c")
        assert e[good] < 1e-2 and e[bad] > 3.0
        g = gates.g2_dataset([e, e])
        assert g["ok"] and g["chosen"] == good and g["w2c"] == store


def test_camera_check_fails_when_both_bad():
    g = gates.g2_dataset([{"w2c": 5.0, "c2w": 9.0}, {"w2c": 1.0, "c2w": 9.0}])
    assert not g["ok"]
    g = gates.g2_dataset([{"w2c": 1.0, "c2w": 9.0}, {"w2c": 1.0, "c2w": 0.5}])
    assert not g["ok"]
