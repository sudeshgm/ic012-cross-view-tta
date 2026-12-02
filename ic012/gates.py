"""Validity gates G1 to G8 (GATES.md). G2 uses ground truth; gates never feed the adaptation."""
import math

import numpy as np
import torch

from .geometry import proj_matrices, triangulate, project

EXPECTED_SEQS = {"dexycb": 10, "panoptic": 6}
# Addendum A1.2: the six sequences of the MVTracker release (scripts/panoptic_studio_preprocessing.py).
PANOPTIC_IDS = ("basketball", "boxes", "football", "juggle", "softball", "tennis")
ARCHIVES = {
    "dexycb": ("dex-ycb-multiview.tar.gz", 1232721722, "acfa2da23c6638b6a4871f001945d3e5eeaae2788f8b2bf2a3cb9db2d4b9105b"),
    "panoptic": ("panoptic-multiview.tar.gz", 7743808833, "a62a52010f679f942902083b8ecdd98fcf127ec2def4cb5074117252df0c86a8"),
}
G2_MAX_PX = 3.0
G3 = dict(A0_AJ=(38.9, 3.0), A0_OA=(75.1, 4.0), B_AJ=(37.8, 3.0))
G4 = dict(A0_AJ=(39.6, 6.0))
E_REF = (40.3, 3.0)
PINS = {
    "mvtap_commit": "b248aea43dd04c79679563abb44bb6bd914e1224",
    "cotracker_commit": "82e02e8029753ad4ef13cf06be7f4fc5facdda4d",
    "cotracker_weights_revision": "bf55ea50d4390e1820a267f131cd6587240fb2c5",
    "dataset_revision": "cccb9128fb95d302c662151e65a09377175c2a3a",
}


def g1_sequence(batch, n_views=4):
    """Per-sequence integrity: shapes match, 4 views, no NaN in frames."""
    v, tr, vis, q = batch["video"], batch["trajectory"], batch["visibility"], batch["query_points"]
    V, T = v.shape[0], v.shape[1]
    ok = (V == n_views and tuple(v.shape[2:]) == (3, 256, 256) and tr.shape[:2] == (V, T) and tr.shape[-1] == 2
          and tuple(vis.shape) == tuple(tr.shape[:3]) and q.shape[0] == V and q.shape[1] == tr.shape[2]
          and not bool(torch.isnan(v).any()))
    return dict(ok=bool(ok), seq_name=str(batch.get("seq_name")), V=int(V), T=int(T), N=int(tr.shape[2]), video_nan=bool(torch.isnan(v).any()))


def select_sequences(dataset, found):
    """Addendum A1.2. found: directory names after view sampling. Returns dict(ok, method, found, selected)."""
    found = sorted(found)
    if dataset == "panoptic":
        if all(i in found for i in PANOPTIC_IDS):
            sel, method = sorted(PANOPTIC_IDS), "listed"
        else:
            sel, method = found[:EXPECTED_SEQS["panoptic"]], "sorted_fallback"
        return dict(ok=len(sel) == EXPECTED_SEQS["panoptic"], method=method, found=found, selected=sel)
    return dict(ok=len(found) == EXPECTED_SEQS[dataset], method="all", found=found, selected=found)


def g1_dataset(archive_check, seq_checks, dataset, selection=None):
    """Archive size and SHA-256, sequence count, loader ids equal to the selected ids, per-sequence checks."""
    name, size, sha = ARCHIVES[dataset]
    a_ok = archive_check.get("size") == size and archive_check.get("sha256") == sha
    ids = [s.get("seq_name") for s in seq_checks]
    n_ok = len(seq_checks) == EXPECTED_SEQS[dataset]
    sel_ok = True
    if selection is not None:
        sel_ok = bool(selection["ok"]) and ids == list(selection["selected"])
    return dict(ok=bool(a_ok and n_ok and sel_ok and all(s["ok"] for s in seq_checks)), archive_ok=bool(a_ok),
                n_seqs=len(seq_checks), expected=EXPECTED_SEQS[dataset], loader_ids=ids,
                selection=selection)


def reproj_error(K, E, gt, vis, w2c, min_views=2):
    """Median reprojection error (px, 256 x 256) of GT visible tracks triangulated from all views."""
    P = proj_matrices(K, E, w2c)
    V = gt.shape[0]
    uv = torch.as_tensor(gt).double().reshape(V, -1, 2)
    w = torch.as_tensor(vis).double().reshape(V, -1)
    ok = w.sum(0) >= min_views
    if int(ok.sum()) == 0:
        return float("nan")
    X = triangulate(P, uv[:, ok], w[:, ok])
    e = (project(P, X) - uv[:, ok]).norm(dim=-1)
    return float(e[w[:, ok] > 0].median())


def g2_sequence(batch):
    K = batch["intrinsic"][:, 0]
    E = batch["extrinsic"][:, 0]
    return {"w2c": reproj_error(K, E, batch["trajectory"], batch["visibility"], True),
            "c2w": reproj_error(K, E, batch["trajectory"], batch["visibility"], False)}


def g2_dataset(errs):
    """errs: list of {'w2c': px, 'c2w': px}. The chosen convention has the lower median over sequences.
    Pass: chosen < 3 px on every sequence and the other convention is worse on every sequence."""
    med = {c: float(np.median([e[c] for e in errs])) for c in ("w2c", "c2w")}
    chosen = "w2c" if med["w2c"] <= med["c2w"] else "c2w"
    other = "c2w" if chosen == "w2c" else "w2c"
    ok = all(math.isfinite(e[chosen]) and e[chosen] < G2_MAX_PX and
             (not math.isfinite(e[other]) or e[other] > e[chosen]) for e in errs)
    return dict(ok=bool(ok), chosen=chosen, w2c=(chosen == "w2c"), median=med)


def _within(x, ref):
    c, tol = ref
    return abs(x - c) <= tol


def g3(mean_a0_aj, mean_a0_oa, mean_b_aj):
    return dict(ok=bool(_within(mean_a0_aj, G3["A0_AJ"]) and _within(mean_a0_oa, G3["A0_OA"]) and
                        _within(mean_b_aj, G3["B_AJ"])), A0_AJ=mean_a0_aj, A0_OA=mean_a0_oa, B_AJ=mean_b_aj)


def g4(mean_a0_aj):
    return dict(ok=bool(_within(mean_a0_aj, G4["A0_AJ"])), A0_AJ=mean_a0_aj)


def e_reproduces(mean_e_aj_dexycb):
    return _within(mean_e_aj_dexycb, E_REF)


def g5(rows):
    """Same query hash in every arm of every sequence (the static check is a unit test)."""
    return bool(all(len(set(r["query_hash"].values())) == 1 for r in rows))


def g6(rows):
    ok = True
    for r in rows:
        for a in ("C", "D"):
            ad = r["adapt"][a]
            ok &= bool(ad["loss_finite"] and ad["weight_l2_diff"] > 0 and ad["restore_hash_ok"])
    return bool(ok)


def g7(rows_by_ds, sha_ok, budget_stop, expected=None):
    expected = EXPECTED_SEQS if expected is None else expected
    ok = not budget_stop and sha_ok
    for d, n in expected.items():
        rows = rows_by_ds.get(d, [])
        ok &= len(rows) == n
        for r in rows:
            for a in ("A0", "B", "C", "D"):
                m = r["arms"].get(a)
                ok &= m is not None and all(math.isfinite(m[k]) for k in ("AJ", "OA"))
    return bool(ok)


def g8(meta):
    """Pins as configured, code commits verified on the host (git rev-parse), weights hash and versions recorded."""
    p = meta.get("pins", {})
    ok = all(p.get(k) == v for k, v in PINS.items())
    pv = meta.get("pins_verified", {})
    ok &= all(pv.get(k) == PINS[k] for k in ("mvtap_commit", "cotracker_commit"))
    ok &= bool(meta.get("weights_sha256")) and bool(meta.get("torch")) and bool(meta.get("cuda")) and bool(meta.get("gpu"))
    return bool(ok)
