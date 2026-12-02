"""Camera matrices, weighted DLT triangulation and projection (torch, float64 inside the solver)."""
import torch


def proj_matrix(K, E, w2c):
    """K (3,3), E (4,4). w2c=True reads E as world-to-camera, False as camera-to-world. Returns P (3,4)."""
    K = torch.as_tensor(K, dtype=torch.float64)
    E = torch.as_tensor(E, dtype=torch.float64)
    Ew = E if w2c else torch.linalg.inv(E)
    return K @ Ew[:3, :]


def proj_matrices(K, E, w2c):
    """K (V,3,3), E (V,4,4) -> P (V,3,4)."""
    return torch.stack([proj_matrix(K[v], E[v], w2c) for v in range(len(K))])


def triangulate(P, uv, w):
    """Weighted DLT.

    P (V,3,4); uv (V,M,2) pixel coordinates; w (V,M) non-negative weights (0 = view not used).
    Returns X (M,3) in float64. Each row of the DLT system of view v is multiplied by w[v].
    Callers must ensure at least 2 views with w > 0 per point; points with fewer are undefined.
    """
    P = torch.as_tensor(P).double()
    uv = torch.as_tensor(uv).double()
    w = torch.as_tensor(w).double()
    if uv.shape[1] == 0:
        return torch.zeros(0, 3, dtype=torch.float64, device=uv.device)
    A1 = uv[..., 0:1] * P[:, None, 2, :] - P[:, None, 0, :]
    A2 = uv[..., 1:2] * P[:, None, 2, :] - P[:, None, 1, :]
    A = torch.cat([A1 * w[..., None], A2 * w[..., None]], 0).permute(1, 0, 2)  # M, 2V, 4
    _, _, Vh = torch.linalg.svd(A)
    X = Vh[:, -1]
    d = X[:, 3:4]
    d = torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
    return X[:, :3] / d


def project(P, X):
    """P (V,3,4), X (M,3) -> uv (V,M,2)."""
    P = torch.as_tensor(P).double()
    X = torch.as_tensor(X).double()
    Xh = torch.cat([X, torch.ones_like(X[:, :1])], 1)
    x = torch.einsum("vij,mj->vmi", P, Xh)
    z = x[..., 2:3]
    z = torch.where(z.abs() < 1e-9, torch.full_like(z, 1e-9), z)
    return x[..., :2] / z


def posthoc_triangulation(tracks, visconf, P, thr=0.6, min_views=2):
    """Arm B (and D+tri). tracks (V,T,N,2), visconf (V,T,N), P (V,3,4).

    For every point and frame with at least `min_views` views where visconf > thr, triangulate by DLT
    with indicator weights over those views and replace the track in all views by the reprojection.
    Other point-frames keep the input track. Visibility is not changed.
    Returns (new_tracks float32, n_replaced).
    """
    V, T, N, _ = tracks.shape
    uv = tracks.reshape(V, T * N, 2)
    w = (visconf.reshape(V, T * N) > thr).double()
    ok = w.sum(0) >= min_views
    out = uv.clone().double()
    if bool(ok.any()):
        X = triangulate(P, uv[:, ok], w[:, ok])
        out[:, ok] = project(P, X)
    return out.reshape(V, T, N, 2).to(tracks.dtype), int(ok.sum())
