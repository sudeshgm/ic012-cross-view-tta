"""Thin wrapper that runs CoTracker3 offline on one view at 256 x 256 coordinates."""
import torch
import torch.nn.functional as F


class Tracker:
    def __init__(self, model, device="cpu", in_hw=(384, 512), iters=4, amp=False):
        self.model, self.device, self.in_hw, self.iters, self.amp = model, device, in_hw, iters, amp

    def __call__(self, video, queries):
        """video (T,3,256,256) in 0..255; queries (N,3) [t,x,y] at 256 x 256 -> tracks (T,N,2), visconf (T,N)."""
        IH, IW = self.in_hw
        T, _, H, W = video.shape
        v = F.interpolate(video.to(self.device).float(), size=(IH, IW), mode="bilinear", align_corners=True)[None]
        q = queries.to(self.device).float()
        qq = torch.stack([q[:, 0].clamp(0, T - 1), q[:, 1] * ((IW - 1) / (W - 1)), q[:, 2] * ((IH - 1) / (H - 1))], 1)
        dev_type = "cuda" if str(self.device).startswith("cuda") else "cpu"
        with torch.autocast(dev_type, dtype=torch.float16, enabled=self.amp):
            tr, vis, conf, _ = self.model(video=v, queries=qq[None], iters=self.iters)
        tr = tr[0].float()
        tr = torch.stack([tr[..., 0] * ((W - 1) / (IW - 1)), tr[..., 1] * ((H - 1) / (IH - 1))], -1)
        return tr, vis[0].float() * conf[0].float()


def run_views(track, frames, query_points):
    """No-grad inference over full sequences. frames (V,T,3,H,W), query_points (V,N,3)."""
    trs, vcs = [], []
    with torch.no_grad():
        for v in range(frames.shape[0]):
            tr, vc = track(frames[v], query_points[v])
            trs.append(tr.cpu())
            vcs.append(vc.cpu())
    return torch.stack(trs), torch.stack(vcs)
