"""Synthetic calibrated multi-view scenes and fake trackers for CPU tests (no data, no weights)."""
import math

import torch

from ic012.geometry import proj_matrices, project


def look_at_w2c(center, target=(0.0, 0.0, 0.0)):
    c = torch.tensor(center, dtype=torch.float64)
    t = torch.tensor(target, dtype=torch.float64)
    z = (t - c) / (t - c).norm()
    up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    x = torch.linalg.cross(up, z)
    x = x / x.norm()
    y = torch.linalg.cross(z, x)
    R = torch.stack([x, y, z])  # rows: camera axes in world
    E = torch.eye(4, dtype=torch.float64)
    E[:3, :3] = R
    E[:3, 3] = -R @ c
    return E


def cameras(V=4, radius=4.0, f=200.0, size=256):
    K = torch.tensor([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]], dtype=torch.float64)
    Ks, Es = [], []
    for v in range(V):
        a = 2 * math.pi * v / V + 0.3
        Ks.append(K.clone())
        Es.append(look_at_w2c((radius * math.cos(a), 0.5 + 0.3 * v, radius * math.sin(a))))
    return torch.stack(Ks), torch.stack(Es)


def scene_points(N=40, T=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    X0 = (torch.rand(N, 3, generator=g, dtype=torch.float64) - 0.5) * 1.5
    vel = (torch.rand(N, 3, generator=g, dtype=torch.float64) - 0.5) * 0.02
    t = torch.arange(T, dtype=torch.float64)[:, None, None]
    return X0[None] + vel[None] * t  # T, N, 3


def make_batch(V=4, T=30, N=40, n_points=None, seed=0, size=256, w2c_store=True, occlude=True, spread_queries=False):
    """Batch in the MV-TAP loader format. Point subset drawn with an unseeded torch.randperm like the loader."""
    K, E = cameras(V, size=size)
    X = scene_points(N, T, seed)
    P = proj_matrices(K, E, True)
    uv = project(P, X.reshape(-1, 3)).reshape(V, T, N, 2)
    vis = torch.ones(V, T, N, dtype=torch.bool)
    if occlude:
        g = torch.Generator().manual_seed(seed + 1)
        vis &= torch.rand(V, T, N, generator=g) > 0.1
    if spread_queries:  # points appear at random frames (per view)
        g2 = torch.Generator().manual_seed(seed + 2)
        appear = torch.randint(0, T, (V, 1, N), generator=g2)
        vis &= torch.arange(T)[None, :, None] >= appear
    first = torch.argmax(vis.int(), dim=1)  # V, N first visible frame
    has = vis.any(1)
    coords = uv[torch.arange(V)[:, None], first, torch.arange(N)[None]]
    t_idx = torch.where(has, first, torch.full_like(first, T))
    q = torch.cat([t_idx[..., None].double(), coords], -1).float()
    if n_points is not None:
        sel = torch.randperm(N)[:n_points]
        uv, vis, q = uv[:, :, sel], vis[:, :, sel], q[:, sel]
    video = torch.zeros(V, T, 3, size, size)
    for v in range(V):
        for t in range(T):
            video[v, t, 0, 0, 0] = v * 1000 + t  # code view and absolute frame for the fake trackers
            video[v, t, 1] = 100.0 + v
    Est = E if w2c_store else torch.linalg.inv(E)
    return dict(video=video, trajectory=uv.float(), visibility=vis, seq_name=f"synth{seed}", query_points=q,
                valid=None, intrinsic=K.float()[:, None].expand(V, T, 3, 3).clone(),
                extrinsic=Est.float()[:, None].expand(V, T, 4, 4).clone(), _uv=uv)


class GTTracker(torch.nn.Module):
    """Perfect tracker for a synthetic batch, called as track(video, queries) at 256 x 256 coordinates.

    Identifies view and absolute frames from the coded pixel, the point from the query position.
    Grid queries (no match) stay still with visconf 0. `noise_view` adds a fixed offset in one view.
    Output = GT + self.offset (a parameter, zero), so losses are differentiable.
    """

    def __init__(self, uv, noise_view=None, noise=3.0):
        super().__init__()
        self.uv = uv.float()  # V, T, N, 2 (full point set)
        self.offset = torch.nn.Parameter(torch.zeros(2))
        self.noise_view, self.noise = noise_view, noise

    def __call__(self, video, queries):
        code = video[:, 0, 0, 0].round().long()
        v = int(code[0] // 1000)
        frames = (code % 1000).tolist()
        W = len(frames)
        tr = torch.zeros(W, len(queries), 2)
        vc = torch.zeros(W, len(queries))
        for j, (t, x, y) in enumerate(queries.tolist()):
            ti = int(round(t))
            cand = self.uv[v, frames[ti]]
            d = (cand - torch.tensor([x, y])).norm(dim=-1)
            k = int(d.argmin())
            if float(d[k]) < 1e-2:
                tr[:, j] = self.uv[v, frames, k]
                vc[:, j] = 1.0
            else:
                tr[:, j] = torch.tensor([x, y])
        if self.noise_view is not None and v == self.noise_view:
            tr = tr + self.noise
        return tr + self.offset, vc


class GraphCountingModel(torch.nn.Module):
    """Fake CoTracker-like module: model(video=(1,T,3,H,W), queries=(1,N,3), iters) -> tracks, vis, conf, None.

    With grad enabled it asserts the window has at most `max_grad_frames` frames and that no other graph
    is alive (every earlier grad output has received its gradient)."""

    def __init__(self, max_grad_frames=24):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(2))
        self.b = torch.nn.Parameter(torch.zeros(1))
        self.max_grad_frames = max_grad_frames
        self.live = 0
        self.max_live = 0
        self.grad_calls = 0
        self.max_T_grad = 0

    def forward(self, video, queries, iters=4):
        B, T = video.shape[:2]
        N = queries.shape[1]
        base = queries[:, None, :, 1:].expand(B, T, N, 2)
        drift = torch.arange(T, dtype=torch.float32)[None, :, None, None] * 0.1
        tr = base + drift + self.w * video.mean() * 1e-3
        vis = torch.full((B, T, N), 0.95) + 0 * self.b
        conf = torch.full((B, T, N), 0.95)
        if torch.is_grad_enabled():
            assert T <= self.max_grad_frames, f"gradient window of {T} frames"
            assert self.live == 0, "two graphs alive at once"
            self.max_T_grad = max(self.max_T_grad, T)
            self.grad_calls += 1
            self.live += 1
            self.max_live = max(self.max_live, self.live)

            def hook(g):
                self.live -= 1
                return g
            tr.register_hook(hook)
        return tr, vis, conf, None


def fake_eval_batch(aj=0.389, oa=0.751, delta=0.5):
    import numpy as np

    def ev(batch, output):
        assert batch["trajectory"].dim() == 5 and output[0].dim() == 5
        return {"average_jaccard": np.array([aj]), "occlusion_accuracy": np.array([oa]),
                "average_pts_within_thresh": np.array([delta])}
    return ev
