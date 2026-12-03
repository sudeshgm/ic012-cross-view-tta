"""Smoke-only diagnostics (never used for a decision): loss-scale ladder and DexYCB point-class breakdown.

The class breakdown uses ground truth to evaluate arms A0 and B on subsets of the 300 drawn points; it never
feeds the adaptation (this module is not imported by the adaptation code).
"""
import numpy as np
import torch

from .adapt import NoScaler, adaptation_inputs, weight_l2_diff
from .losses import step_c, step_d
from .metrics import evaluate
from .windows import make_schedule

CLASS_NAMES = {0: "hand", 1: "moving_object", 2: "static_object"}
MOVE_THR = 1e-4


def dexycb_classes(npz_path):
    """Class per point of a DexYCB tracks_3d.npz: 0 hand, 1 moving YCB object, 2 static YCB objects.

    Rule of the MVTracker DexYCB loader: an object whose mean 3D displacement per frame is >= 1e-4 and that is
    not the hand is moving. Returns (classes (N,), info dict with the npz keys and shapes).
    """
    d = np.load(npz_path, allow_pickle=True)
    info = {k: list(d[k].shape) for k in d.files if hasattr(d[k], "shape")}
    t3 = d["tracks_3d"]
    oid = d["object_ids"]
    names = d["object_id_to_name"].item()
    hand = {v: k for k, v in names.items()}["mano-right-hand"]
    cls = np.full(len(oid), 2, dtype=np.int64)
    cls[oid == hand] = 0
    for o in np.unique(oid):
        if o == hand:
            continue
        mv = np.linalg.norm(t3[1:, oid == o] - t3[:-1, oid == o], axis=-1).mean()
        if mv >= MOVE_THR:
            cls[oid == o] = 1
    return cls, dict(keys=info, n_points=int(len(oid)),
                     per_class={CLASS_NAMES[c]: int((cls == c).sum()) for c in (0, 1, 2)})


def drawn_indices(n_points, num_points=300, seed=0):
    """The loader's draw: torch.manual_seed(seed) then torch.randperm(N)[:num_points]."""
    torch.manual_seed(seed)
    return torch.randperm(n_points)[:min(int(num_points), int(n_points))]


def subset_batch(b, idx):
    out = dict(b)
    out["trajectory"] = b["trajectory"][:, :, idx]
    out["visibility"] = b["visibility"][:, :, idx]
    out["query_points"] = b["query_points"][:, idx]
    return out


def dexycb_breakdown(eval_batch, b, npz_path, a0, b_tracks, num_points=300):
    """A0 and B evaluated on all drawn points and on each point class. a0 = (tracks, visconf); b_tracks (V,T,N,2)."""
    cls, info = dexycb_classes(npz_path)
    sel = drawn_indices(len(cls), num_points)
    npz = np.load(npz_path, allow_pickle=True)
    vis_ref = torch.from_numpy(npz["tracks_2d_visibilities"][:, :, sel.numpy()]).bool()
    check = bool(vis_ref.shape == b["visibility"].shape and torch.equal(vis_ref, b["visibility"]))
    out = dict(info=info, draw_reproduced=check)
    if not check:
        return out
    c = torch.from_numpy(cls)[sel]
    out["drawn_per_class"] = {CLASS_NAMES[k]: int((c == k).sum()) for k in (0, 1, 2)}
    groups = {"all": torch.ones_like(c, dtype=torch.bool), "dynamic": c <= 1, "hand": c == 0,
              "moving_object": c == 1, "static_object": c == 2}
    for name, m in groups.items():
        idx = torch.nonzero(m).flatten()
        if len(idx) == 0:
            continue
        sb = subset_batch(b, idx)
        out[name] = dict(n=int(len(idx)),
                         A0=evaluate(eval_batch, sb, a0[0][:, :, idx], a0[1][:, :, idx]),
                         B=evaluate(eval_batch, sb, b_tracks[:, :, idx], a0[1][:, :, idx]))
    return out


def scale_probe(ctx, b, P, kind, scales, seed_index=0):
    """One adaptation step from the public weights for each initial loss scale; reports whether the scaler skipped
    the step, the unscaled gradient norm and the weight change. Smoke only."""
    from .session import restore  # local import: session imports this module
    inputs = adaptation_inputs(b)
    T = inputs["video"].shape[1]
    out = []
    for sc in scales:
        restore(ctx)
        plan = make_schedule(inputs["query_points"], T, 1, ctx.n_adapt, 1000 + b["_index"], b["_a0"][0])[0]
        scaler = ctx.scaler_factory(init_scale=float(sc)) or NoScaler()
        ctx.model.train()
        opt = torch.optim.Adam(ctx.model.parameters(), lr=1e-5)
        opt.zero_grad(set_to_none=True)
        vids = inputs["video"][:, plan["start"]:plan["start"] + plan["W"]]
        backward = lambda loss: scaler.scale(loss).backward()
        r = step_c(ctx.track, vids, plan, backward) if kind == "C" else step_d(ctx.track, vids, plan, P, backward)
        gn = None
        if r["loss"] is not None:
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(ctx.model.parameters(), float("inf")))
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped = scaler.get_scale() < before
        else:
            skipped = None
        out.append(dict(init_scale=float(sc), loss=r["loss"], skipped=skipped, grad_norm_unscaled=gn,
                        weight_l2_diff=weight_l2_diff(ctx.model, ctx.base_sd)))
        ctx.model.eval()
    restore(ctx)
    return out
