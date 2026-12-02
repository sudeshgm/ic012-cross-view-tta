"""Window and adaptation-query schedule (PREREG sections 4 and 11, addendum A1.1).

Uses only frame count, image size, the benchmark query points (time, x, y) of each view and the tracks of the
unadapted tracker (arm A0); never ground truth.
"""
import hashlib
import torch

MAX_WINDOW = 24


def window_length(T, max_window=MAX_WINDOW):
    return min(max_window, int(T))


def grid_points(n_side=16, size=256):
    """Regular n_side x n_side grid of pixel centres on a size x size image, raster order, (x, y)."""
    step = size / n_side
    c = torch.arange(n_side, dtype=torch.float64) * step + step / 2
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], 1).float()


SRC_FILLER, SRC_BENCH, SRC_BASE = 0, 1, 2


def make_schedule(query_points, T, steps, n_adapt, seed, base_tracks, max_window=MAX_WINDOW, size=256):
    """Return the list of `steps` step plans, identical for arms C and D (addendum A1.1).

    query_points: (V, N, 3) benchmark queries [t, x, y] per view (t == T means never visible in that view).
    base_tracks: (V, T, N, 2) tracks of the unadapted public-weights tracker (arm A0) for the same queries.
    Each plan: dict(start, W, queries (V, n_adapt, 3) with times relative to the window start,
    point_idx (V, n_adapt) long: benchmark point index or -1 for grid filler,
    source (V, n_adapt) long: 0 filler, 1 benchmark query inside the window, 2 base-tracker position).
    The generator is torch.Generator().manual_seed(seed); per step: one randint for the start,
    one randperm over the candidate point indices, one randperm over the 256 grid points.
    """
    q = torch.as_tensor(query_points).float()
    base = torch.as_tensor(base_tracks).float()
    V, N, _ = q.shape
    W = window_length(T, max_window)
    g = torch.Generator().manual_seed(int(seed))
    grid = grid_points(16, size)
    plans = []
    for _ in range(steps):
        start = int(torch.randint(0, int(T) - W + 1, (1,), generator=g).item())
        t = q[..., 0]
        valid = t < T  # (V, N): the point has a benchmark query in this view
        inwin = valid & (t >= start) & (t < start + W)
        cand = torch.nonzero(valid.any(0)).flatten()
        perm = cand[torch.randperm(len(cand), generator=g)]
        sel = perm[:n_adapt]
        gperm = torch.randperm(len(grid), generator=g)
        qs = torch.zeros(V, n_adapt, 3)
        idx = torch.full((V, n_adapt), -1, dtype=torch.long)
        src = torch.zeros(V, n_adapt, dtype=torch.long)
        for v in range(V):
            mine = sel[valid[v, sel]]
            k = len(mine)
            win = inwin[v, mine]
            qs[v, :k, 0] = torch.where(win, q[v, mine, 0] - start, torch.zeros(k))
            qs[v, :k, 1:] = torch.where(win[:, None], q[v, mine, 1:], base[v, start, mine])
            idx[v, :k] = mine
            src[v, :k] = torch.where(win, torch.full((k,), SRC_BENCH), torch.full((k,), SRC_BASE))
            fill = n_adapt - k
            if fill > 0:
                gp = grid[gperm[:fill]] if fill <= len(grid) else grid[gperm].repeat(fill // len(grid) + 1, 1)[:fill]
                qs[v, k:, 0] = 0.0
                qs[v, k:, 1:] = gp
        plans.append(dict(start=start, W=W, queries=qs, point_idx=idx, source=src))
    return plans


def schedule_hash(plans):
    h = hashlib.sha256()
    for p in plans:
        h.update(str((p["start"], p["W"])).encode())
        h.update(p["queries"].numpy().tobytes())
        h.update(p["point_idx"].numpy().tobytes())
        h.update(p["source"].numpy().tobytes())
    return h.hexdigest()
