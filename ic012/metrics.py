"""Evaluation helpers (use ground truth; never imported by the adaptation code)."""
import numpy as np
import torch


def evaluate(eval_batch, batch, tracks, visconf):
    """MV-TAP eval_batch, unchanged; views pooled. tracks (V,T,N,2), visconf (V,T,N) = vis * conf.

    eval_batch thresholds vis * conf > 0.6; we pass visconf as vis and ones as conf.
    Returns AJ, <delta_avg and OA in percent.
    """
    b = {k: batch[k][None] for k in ("video", "trajectory", "visibility", "query_points")}
    out = (tracks[None].float(), visconf[None].float(), torch.ones_like(visconf[None]).float(), None)
    m = eval_batch(b, out)
    return dict(AJ=100 * float(m["average_jaccard"][0]),
                delta_avg=100 * float(m["average_pts_within_thresh"][0]),
                OA=100 * float(m["occlusion_accuracy"][0]))


def path_length(tracks, gt_vis):
    """Mean per-point path length of predicted tracks over frames where the ground-truth point is visible.

    For each (view, point): sum of |p_t - p_{t-1}| over consecutive frame pairs with the point visible in
    the ground truth at both frames; averaged over (view, point) pairs with at least one such pair.
    """
    tr = np.asarray(tracks, dtype=np.float64)
    vis = np.asarray(gt_vis).astype(bool)
    step = np.linalg.norm(tr[:, 1:] - tr[:, :-1], axis=-1)  # V, T-1, N
    pair = vis[:, 1:] & vis[:, :-1]
    tot = (step * pair).sum(1)
    cnt = pair.sum(1)
    ok = cnt > 0
    return float(tot[ok].mean()) if ok.any() else float("nan")
