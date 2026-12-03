#!/usr/bin/env python3
"""CV-TTA kill test: one GPU session (S0 smoke, S1 DexYCB, S2 Panoptic).

Run from the repository root at the frozen commit:
    python scripts/gpu_ic012.py --session S0 --work WORK_DIR --out OUT_DIR
    python scripts/gpu_ic012.py --session S1 --work WORK_DIR --out OUT_DIR [--arm-e]
    python scripts/gpu_ic012.py --session S2 --work WORK_DIR --out OUT_DIR [--arm-e]

Fetches pinned code, weights and data on the GPU host only; verifies pins and hashes; runs gates G1 to G4
before any adaptation (status INVALID on failure); writes one JSON per sequence as it finishes,
run_meta.json and SHA256SUMS.txt; stops by itself at the session budget (status BUDGET_STOP).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from ic012 import gates, session  # noqa: E402
from ic012.io_utils import sha256_file, write_json, write_sha256sums  # noqa: E402

PINS = dict(gates.PINS)
MVTAP_URL = "https://github.com/cvlab-kaist/MV-TAP"
COTRACKER_URL = "https://github.com/facebookresearch/co-tracker"
DATASET_REPO = "ethz-vlg/mv3dpt-datasets"
WEIGHTS_REPO, WEIGHTS_FILE = "facebook/cotracker3", "scaled_offline.pth"
MVTAP_CKPT_GDRIVE_ID = "1sCml0BL6VQGy-MGgpidz2-BdymAJhboU"
MARKER = {"dexycb": "tracks_3d.npz", "panoptic": "tapvid3d_annotations.npz"}
SAMPLER = {"dexycb": "scripts/sample_dexycb_views.py", "panoptic": "scripts/sample_panoptic_views.py"}
SESSION_DATASETS = {"S0": ("dexycb", "panoptic"), "S1": ("dexycb",), "S2": ("panoptic",)}
MVTAP_CFG = dict(window_len=16, stride=4, corr_radius=3, corr_levels=4, num_virtual_tracks=64, hidden_dim=256,
                 latent_dim=128, model_resolution_H=384, model_resolution_W=512, use_checkpoint=False,
                 view_att=True, use_cam_embed=True, bilinear_mode="border")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, choices=["S0", "S1", "S2"])
    ap.add_argument("--work", required=True, help="scratch dir on the GPU host (data, clones, weights)")
    ap.add_argument("--out", required=True, help="output dir (only small JSON and logs)")
    ap.add_argument("--arm-e", action="store_true", help="optional arm E (S1/S2 only; outside the decision rule)")
    ap.add_argument("--steps", type=int, default=session.STEPS, help="S; changed only by a PREREG addendum")
    ap.add_argument("--n-adapt", type=int, default=session.N_ADAPT, help="N; changed only by a PREREG addendum")
    ap.add_argument("--scaler-init-scale", type=float, default=session.DEFAULT_INIT_SCALE,
                    help="GradScaler init_scale; non-default only with a 'SCALER: init_scale = <v>' line in the addenda")
    args = ap.parse_args()

    T0 = time.time()
    cap_h = session.SESSION_CAP_H[args.session]
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)
    logf = open(os.path.join(args.out, f"log_{args.session}.txt"), "a")

    def log(*a):
        s = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    def sh(cmd, check=True):
        log("$", cmd)
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if r.stdout.strip():
            log(r.stdout[-2000:])
        if r.returncode:
            log("rc", r.returncode, r.stderr[-3000:])
            if check:
                raise RuntimeError(f"command failed: {cmd}")
        return r

    meta = dict(session=args.session, budget_h=cap_h, steps=args.steps, n_adapt=args.n_adapt, pins=PINS,
                start_unix=T0, status="STARTING", fetch_s={}, archives={}, disk={})
    try:
        meta["repo_commit"] = sh(f"git -C {REPO} rev-parse HEAD").stdout.strip()
        meta["repo_dirty"] = bool(sh(f"git -C {REPO} status --porcelain --untracked-files=no").stdout.strip())
        if args.steps != session.STEPS or args.n_adapt != session.N_ADAPT:
            addenda = open(os.path.join(REPO, "PREREG_ADDENDA.md")).read()
            if not session.addendum_allows(addenda, args.steps, args.n_adapt):
                raise RuntimeError("non-default S/N requires a 'REDUCTION: S = .., N = ..' line in PREREG_ADDENDA.md")
        meta["scaler_init_scale"] = args.scaler_init_scale
        if not session.scaler_allowed(open(os.path.join(REPO, "PREREG_ADDENDA.md")).read(), args.scaler_init_scale):
            raise RuntimeError("non-default --scaler-init-scale requires a 'SCALER: init_scale = <value>' line in PREREG_ADDENDA.md")
        sh(f"{sys.executable} -m pip install -q mediapy imageio einops huggingface_hub" + (" gdown" if args.arm_e else ""))

        # code pins
        mvt = os.path.join(args.work, "MV-TAP")
        cot = os.path.join(args.work, "co-tracker")
        for url, d, pin, key in ((MVTAP_URL, mvt, PINS["mvtap_commit"], "mvtap_commit"),
                                 (COTRACKER_URL, cot, PINS["cotracker_commit"], "cotracker_commit")):
            if not os.path.isdir(d):
                sh(f"git clone -q {url} {d}")
            sh(f"git -C {d} checkout -q {pin}")
            got = sh(f"git -C {d} rev-parse HEAD").stdout.strip()
            meta.setdefault("pins_verified", {})[key] = got
            if got != pin:
                raise RuntimeError(f"pin mismatch {key}: {got}")

        from huggingface_hub import hf_hub_download
        wdir = os.path.join(args.work, "weights")
        wpath = hf_hub_download(WEIGHTS_REPO, WEIGHTS_FILE, revision=PINS["cotracker_weights_revision"], local_dir=wdir)
        meta["weights_sha256"] = sha256_file(wpath)
        meta["weights_size"] = os.path.getsize(wpath)
        log("weights", meta["weights_sha256"])

        # data (G1 archive part)
        roots = {}
        selections = {}
        for ds in SESSION_DATASETS[args.session]:
            t = time.time()
            fname, size, sha = gates.ARCHIVES[ds]
            dst_root = os.path.join(args.work, "datasets")
            os.makedirs(dst_root, exist_ok=True)
            meta["disk"][f"{ds}_before"] = sh(f"df -h {args.work}").stdout
            ap_ = hf_hub_download(DATASET_REPO, fname, repo_type="dataset", revision=PINS["dataset_revision"],
                                  local_dir=os.path.join(args.work, "dl"))
            got_size, got_sha = os.path.getsize(ap_), sha256_file(ap_)
            meta["archives"][ds] = dict(file=fname, size=got_size, sha256=got_sha, ok=(got_size == size and got_sha == sha))
            log(ds, "archive", got_size, got_sha)
            if not meta["archives"][ds]["ok"]:
                meta["status"] = "INVALID"
                meta["invalid_gate"] = "G1"
                raise SystemExit(0)
            ext = os.path.join(dst_root, ds + "_raw")
            os.makedirs(ext, exist_ok=True)
            sh(f"tar xzf {ap_} -C {ext}")
            os.remove(ap_)  # archive on the GPU host scratch disk only
            meta["disk"][f"{ds}_after"] = sh(f"df -h {args.work}").stdout
            raw = find_root(ext, MARKER[ds])
            fps = os.path.join(dst_root, ds + "_fps4")
            if not os.path.isdir(fps):
                sh(f"cd {mvt} && {sys.executable} {SAMPLER[ds]} --method fps --num-views 4 --src {raw} --dst {fps}")
            found = sorted(d_ for d_ in os.listdir(fps) if os.path.isdir(os.path.join(fps, d_)))
            sel = gates.select_sequences(ds, found)
            selections[ds] = sel
            log(ds, "sequences found", found, "selected", sel["selected"], sel["method"])
            if not sel["ok"]:
                meta["status"] = "INVALID"
                meta["invalid_gate"] = "G1"
                meta["selection"] = selections
                raise SystemExit(0)
            seldir = os.path.join(dst_root, ds + "_selected")
            os.makedirs(seldir, exist_ok=True)
            for sid in sel["selected"]:
                link = os.path.join(seldir, sid)
                if not os.path.islink(link):
                    os.symlink(os.path.abspath(os.path.join(fps, sid)), link)
            roots[ds] = seldir
            meta["n_raw_seqs"] = {**meta.get("n_raw_seqs", {}), ds: count_seqs(raw, MARKER[ds])}
            meta["fetch_s"][ds] = time.time() - t
            log(ds, "ready", roots[ds], f"{meta['fetch_s'][ds]:.0f}s")

        import torch
        sys.path.insert(0, mvt)
        os.chdir(mvt)
        from data.dexycb import DexYCB
        from data.panoptic import Panoptic
        from model_utils import eval_batch

        meta.update(torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        meta["pip_freeze"] = sh(f"{sys.executable} -m pip freeze", check=False).stdout.splitlines()
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        pred = torch.hub.load(cot, "cotracker3_offline", source="local", pretrained=False)
        sd = torch.load(wpath, map_location="cpu")
        pred.model.load_state_dict(sd)
        model = pred.model.cuda().eval()

        from ic012.adapt import state_hash
        from ic012.budget import Budget
        from ic012.tracker import Tracker
        meta["base_state_hash"] = state_hash(model)
        loaders = {}
        if "dexycb" in roots:
            loaders["dexycb"] = DexYCB(roots["dexycb"], num_points=300)
        if "panoptic" in roots:
            loaders["panoptic"] = Panoptic(roots["panoptic"], num_points=300)
        meta["n_loader_seqs"] = {k: len(v) for k, v in loaders.items()}
        meta["selection"] = selections

        arm_e = None
        if args.arm_e and args.session in ("S1", "S2"):
            arm_e = make_arm_e(args, mvt, sh, log, meta, torch)

        def mem_reset():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        def mem_peak():
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated() / 1e9

        ctx = session.Ctx(model=model, track=Tracker(model, "cuda", amp=True), eval_batch=eval_batch, loaders=loaders,
                          out_dir=args.out, log=log, budget=Budget(cap_h * 3600, t0=T0), device="cuda",
                          scaler_factory=lambda init_scale=None: torch.amp.GradScaler(
                              "cuda", init_scale=args.scaler_init_scale if init_scale is None else init_scale),
                          archive_checks={ds: meta["archives"][ds] for ds in roots}, selections=selections, arm_e=arm_e,
                          steps=args.steps, n_adapt=args.n_adapt, mem_reset=mem_reset, mem_peak=mem_peak)
        if args.session == "S0":
            session.run_smoke(ctx, meta)
        else:
            session.run_full(ctx, args.session, meta)
    except SystemExit:
        pass
    except Exception as e:
        meta["status"] = "ERROR"
        meta["error"] = repr(e)
        log("ERROR", traceback.format_exc())
    finally:
        meta["wall_s"] = time.time() - T0
        meta["wall_h"] = meta["wall_s"] / 3600
        log("status", meta["status"], f"{meta['wall_h']:.2f} h")
        logf.close()
        write_json(os.path.join(args.out, "run_meta.json"), meta)
        write_sha256sums(args.out)


def find_root(base, marker):
    """Directory whose sub-directories hold `marker` (the dataset root expected by the view samplers)."""
    best = None
    for d, _, files in os.walk(base):
        if marker in files:
            parent = os.path.dirname(d)
            if best is None or len(parent) < len(best):
                best = parent
    if best is None:
        raise RuntimeError(f"no {marker} under {base}")
    return best


def count_seqs(root, marker):
    return sum(os.path.isfile(os.path.join(root, d, marker)) for d in os.listdir(root))


def make_arm_e(args, mvt, sh, log, meta, torch):
    """Optional arm E: released MV-TAP weights, inference only. Failure only marks E as not run."""
    try:
        ck = os.path.join(args.work, "weights", "mvtap.ckpt")
        if not os.path.isfile(ck):
            sh(f"{sys.executable} -m gdown --id {MVTAP_CKPT_GDRIVE_ID} -O {ck}")
        meta["arm_E_ckpt"] = dict(size=os.path.getsize(ck), sha256=sha256_file(ck))
        from models.mvtap import MVTAP
        m = MVTAP(**MVTAP_CFG)
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
        m.load_state_dict(sd)
        m = m.cuda().eval()

        def run(b):
            with torch.no_grad():
                out = m(b["video"][None].cuda(), b["query_points"][None].clone().float().cuda(),
                        b["intrinsic"][None].cuda(), b["extrinsic"][None].cuda(), iters=4, is_train=False)
            tr, vis, conf = out[0][0].float().cpu(), out[1][0].float().cpu(), out[2][0].float().cpu()
            return tr, vis * conf
        return run
    except Exception:
        meta["arm_E"] = "not run: " + traceback.format_exc()[-500:]
        log("arm E not available", meta["arm_E"])
        return None


if __name__ == "__main__":
    main()
