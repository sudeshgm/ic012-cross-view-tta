"""Adaptation losses (PREREG sections 3, 4 and 11).

Inputs are frames, camera matrices and the step plan built from the benchmark query points only.
`track(video, queries)` maps a window video (W,3,256,256) and queries (N,3) [t,x,y] at 256 x 256 to
(tracks (W,N,2) at 256 x 256, visconf (W,N) = vis * conf). It is differentiable when grad is enabled.
`backward(loss)` runs the (optionally scaled) backward pass of a scalar loss.
Every gradient pass is backpropagated before the next one starts: one graph in memory at a time.
"""
import torch
import torch.nn.functional as F

from .geometry import triangulate, project

HUBER_DELTA = 1.0
C_VIS_THR = 0.5
D_VIS_THR = 0.6
D_MIN_OTHER_VIEWS = 2
D_MIN_VALID = 8


def huber_xy(pred, target):
    """Huber (delta 1.0) summed over x and y; returns per-point values."""
    return F.huber_loss(pred.float(), target.float(), reduction="none", delta=HUBER_DELTA).sum(-1)


def step_c(track, vids, plan, backward):
    """Arm C, one step on all views. vids (V,W,3,H,W). Returns dict with loss (float or None) and counts.

    Per view: (1) no-grad forward pass to get the last-frame positions p and the valid mask
    (visconf at the last frame > 0.5); (2) backward-in-time pass from p (leaf with grad) on the
    time-reversed window, Huber distance at the query time to the query position, backward;
    (3) forward pass with grad, backpropagate dL/dp into it. This is the exact gradient of the
    two-pass cycle loss with one graph alive at a time. View losses are averaged over views with
    at least one valid point.
    """
    V, W = vids.shape[0], vids.shape[1]
    Q = plan["queries"]
    first = []
    with torch.no_grad():
        for v in range(V):
            tr, vc = track(vids[v], Q[v])
            first.append((tr[-1].detach().float(), (vc[-1] > C_VIS_THR)))
    views = [v for v in range(V) if int(first[v][1].sum()) > 0]
    if not views:
        return dict(loss=None, n_views=0, n_valid=0)
    total, n_valid = 0.0, 0
    for v in views:
        p_end, valid = first[v]
        q = Q[v].to(p_end.device)
        p = p_end.clone().requires_grad_(True)
        qb = torch.cat([torch.zeros(len(p), 1, device=p.device), p], 1)
        trb, _ = track(torch.flip(vids[v], [0]), qb)
        tq = q[:, 0].round().long().clamp(0, W - 1)
        back = trb[W - 1 - tq, torch.arange(len(q), device=trb.device)]
        loss = huber_xy(back[valid], q[valid, 1:].to(back.device)).mean()
        backward(loss / len(views))
        del trb, back
        if p.grad is not None:
            gp = p.grad.detach().clone()
            tr1, _ = track(vids[v], Q[v])
            tr1[-1].float().backward(gp)
            del tr1
        total += float(loss.detach()) / len(views)
        n_valid += int(valid.sum())
    return dict(loss=total, n_views=len(views), n_valid=n_valid)


def d_targets(tracks, visconf, point_idx, P):
    """Leave-one-view-out triangulation targets for arm D.

    tracks (V,W,N,2), visconf (V,W,N) from the no-grad pass; point_idx (V,N) benchmark point index
    per query slot (-1 = grid filler, never matched); P (V,3,4).
    Returns per view v: (mask (W,N) bool of valid point-frames, target (M,2) float32) or None.
    Valid: the slot holds a benchmark point, view v is confident (> 0.6), and at least 2 other views
    hold the same point with visconf > 0.6 at that frame. Weights are the confidence indicator.
    """
    V, W, N, _ = tracks.shape
    out = []
    for v in range(V):
        others = [u for u in range(V) if u != v]
        uv = torch.zeros(len(others), W, N, 2, dtype=torch.float64)
        w = torch.zeros(len(others), W, N, dtype=torch.float64)
        idx_v = point_idx[v]
        for k, u in enumerate(others):
            slot = {int(p): j for j, p in enumerate(point_idx[u].tolist()) if p >= 0}
            for j in range(N):
                pj = int(idx_v[j])
                if pj >= 0 and pj in slot:
                    s = slot[pj]
                    uv[k, :, j] = tracks[u, :, s].double().cpu()
                    w[k, :, j] = (visconf[u, :, s].cpu() > D_VIS_THR).double()
        mask = (w.sum(0) >= D_MIN_OTHER_VIEWS) & (visconf[v].cpu() > D_VIS_THR) & (idx_v.cpu() >= 0)[None, :]
        if int(mask.sum()) < D_MIN_VALID:
            out.append(None)
            continue
        X = triangulate(P[others], uv[:, mask], w[:, mask])
        tgt = project(P[v:v + 1], X)[0].float()
        out.append((mask, tgt))
    return out


def step_d(track, vids, plan, P, backward):
    """Arm D, one step: no-grad targets for all views first, then one view's graph at a time."""
    V = vids.shape[0]
    Q = plan["queries"]
    trs, vcs = [], []
    with torch.no_grad():
        for v in range(V):
            tr, vc = track(vids[v], Q[v])
            trs.append(tr.detach().float().cpu())
            vcs.append(vc.detach().float().cpu())
    tg = d_targets(torch.stack(trs), torch.stack(vcs), plan["point_idx"], P)
    views = [v for v in range(V) if tg[v] is not None]
    if not views:
        return dict(loss=None, n_views=0, n_valid=0)
    total, n_valid = 0.0, 0
    for v in views:
        mask, tgt = tg[v]
        tr, _ = track(vids[v], Q[v])
        loss = huber_xy(tr[mask.to(tr.device)], tgt.to(tr.device)).mean()
        backward(loss / len(views))
        total += float(loss.detach()) / len(views)
        n_valid += int(mask.sum())
        del tr, loss
    return dict(loss=total, n_views=len(views), n_valid=n_valid)
