"""Per-sequence test-time adaptation (arms C and D). Reads frames, cameras and benchmark queries only."""
import hashlib
import math
import time

import torch

from .losses import step_c, step_d

ALLOWED_KEYS = ("video", "query_points", "intrinsic", "extrinsic", "seq_name")
LR = 1e-5
BETAS = (0.9, 0.999)


def adaptation_inputs(batch):
    """Copy only the keys the adaptation may read."""
    return {k: batch[k] for k in ALLOWED_KEYS if k in batch}


def state_hash(model):
    h = hashlib.sha256()
    for k, t in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def weight_l2_diff(model, base_sd):
    s = 0.0
    for k, t in model.state_dict().items():
        if t.is_floating_point():
            s += float(((t.detach().cpu().double() - base_sd[k].double()) ** 2).sum())
    return math.sqrt(s)


class NoScaler:
    """Stand-in for torch.amp.GradScaler when mixed precision is off (CPU tests)."""

    def scale(self, x):
        return x

    def step(self, opt):
        opt.step()

    def update(self):
        pass

    def get_scale(self):
        return 1.0

    def unscale_(self, opt):
        pass


def adapt_sequence(model, track, inputs, P, kind, plans, scaler=None, budget=None, log=None):
    """Run len(plans) Adam steps of arm `kind` ('C' or 'D') from the model's current weights.

    inputs: output of adaptation_inputs(); P (V,3,4). Returns dict with the loss curve and counters.
    The caller restores the base weights before and after (hash checked).
    """
    assert kind in ("C", "D")
    frames = inputs["video"]
    scaler = scaler or NoScaler()
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=BETAS, weight_decay=0.0)
    curve, skipped_no_valid, skipped_nonfinite, step_s, scale_trace, updated = [], 0, 0, [], [], []
    for i, plan in enumerate(plans):
        if budget is not None:
            budget.check("adapt_step")
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        s, W = plan["start"], plan["W"]
        vids = frames[:, s:s + W]
        backward = lambda loss: scaler.scale(loss).backward()
        r = step_c(track, vids, plan, backward) if kind == "C" else step_d(track, vids, plan, P, backward)
        if r["loss"] is None:
            skipped_no_valid += 1
            curve.append(None)
            updated.append(False)
            scale_trace.append(scaler.get_scale())
        else:
            curve.append(r["loss"])
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped = scaler.get_scale() < before
            skipped_nonfinite += int(skipped)
            updated.append(not skipped)
            scale_trace.append(scaler.get_scale())
        step_s.append(time.time() - t0)
        if budget is not None:
            budget.record("adapt_step", step_s[-1])
        if log:
            log(f"{kind} step {i} loss {r['loss']} views {r['n_views']} valid {r['n_valid']} "
                f"updated {updated[-1]} scale {scale_trace[-1]} {step_s[-1]:.2f}s")
    model.eval()
    finite = all(c is None or math.isfinite(c) for c in curve)
    return dict(loss_curve=curve, steps=len(plans), skipped_no_valid=skipped_no_valid,
                skipped_nonfinite_grad=skipped_nonfinite, updated_steps=int(sum(updated)), scale_trace=scale_trace,
                loss_finite=finite, step_seconds=step_s)
