# S0 smoke (budget 1.0 T4-hour)

Purpose: check data, cameras and the baseline before any full session, and measure time and memory for the reduction rule (PREREG sections 9 and 11). No result of this session enters the decision.

## Setup (identical for every session)
```bash
export WORK=/path/to/scratch/ic012_work      # large scratch disk, see disk needs above
export OUT=/path/to/outputs/ic012_out_S0      # empty; only this is copied back
git clone "$REPO_URL" ic012_repo   # REPO_URL: the public repository that holds this file
cd ic012_repo
git checkout 20bd180218faf08eab7a2951e8424ff03ec2af9e
git rev-parse HEAD                            # must print 20bd180218faf08eab7a2951e8424ff03ec2af9e
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h "$(dirname "$WORK")"
```

## Pins (verified by the script; a mismatch stops it)
| Item | Pin |
|---|---|
| This repository | `20bd180218faf08eab7a2951e8424ff03ec2af9e` |
| MV-TAP code (loaders, view samplers, `eval_batch`) | github.com/cvlab-kaist/MV-TAP `b248aea43dd04c79679563abb44bb6bd914e1224` |
| CoTracker3 code | github.com/facebookresearch/co-tracker `82e02e8029753ad4ef13cf06be7f4fc5facdda4d` (torch.hub, local checkout) |
| CoTracker3 weights | Hugging Face `facebook/cotracker3` revision `bf55ea50d4390e1820a267f131cd6587240fb2c5`, `scaled_offline.pth` (SHA-256 recorded) |
| Data | Hugging Face dataset `ethz-vlg/mv3dpt-datasets` revision `cccb9128fb95d302c662151e65a09377175c2a3a`: `dex-ycb-multiview.tar.gz` 1,232,721,722 B sha256 `acfa2da23c6638b6a4871f001945d3e5eeaae2788f8b2bf2a3cb9db2d4b9105b`; `panoptic-multiview.tar.gz` 7,743,808,833 B sha256 `a62a52010f679f942902083b8ecdd98fcf127ec2def4cb5074117252df0c86a8` |
| Extra pip packages (installed by the script) | mediapy, imageio, einops, huggingface_hub (+ gdown for arm E) |

The script clones the two code repositories into `$WORK`, downloads the weights and the archive(s) into `$WORK`, checks size and SHA-256, extracts, deletes the archive from `$WORK`, samples 4 views by farthest-point sampling, and loads the sequences with `torch.manual_seed(0)` before each load.

## Command
```bash
python scripts/gpu_ic012.py --session S0 --work "$WORK" --out "$OUT" 2>&1 | tail -n 200
```
Budget: 1.0 T4-hour, enforced by the script from its own start (download included). Expected about 0.45 h (download 1.2 GB + 7.7 GB and extraction dominate).

## What it does
1. Pins, weights, both archives (size and SHA-256 = gate G1 archive part), extraction, view sampling.
2. Both datasets: sequence selection (Panoptic: the six listed ids, else the first six sorted ids; addendum A1.2) and load; G1 (10 DexYCB, 6 Panoptic sequences, found/selected/loader ids recorded, shapes, no NaN) and G2 (camera convention, median reprojection < 3 px) with the per-sequence values.
3. DexYCB: A0 and B on all 10 sequences, G3 values. Panoptic: A0 and B on all 6 selected sequences (full-length T = 150 inference test, peak memory), G4 value.
4. On sequence 0 of each dataset: 12 adaptation steps of C and of D at N = 256 with the default GradScaler (per step: updated or skipped, loss scale, seconds, peak memory) and 1 step of each at N = 128; weights restored and hash-checked after each.
4b. Diagnostics (smoke only): one step of C and of D from the public weights at initial loss scales 4096, 256, 16 and 1 (skipped or not, unscaled gradient norm, weight change); on DexYCB, A0 and B on each class of the 300 drawn points (hand, moving object, static objects) with the draw verified against the loader, and the key list of `tracks_3d.npz`.
5. `schedule_coverage` for every sequence: slots from benchmark queries, from A0 positions and grid fillers, and the number of steps expected to update (addendum A1.1).
6. Projection of S1 + S2 hours and the reduction-rule choice, total <= 8.0 h and each session <= 4.5 h (`projection`).

## Expected outputs in `$OUT`
- `results_smoke.json`: per dataset `scale_probe`, `pool_diagnostic` (DexYCB), `timing` with `updated_steps`, `skipped_nonfinite_grad`, `scale_trace`; `G1`, `G2`, `G3` (DexYCB), A0/B records, `timing` (C, D step seconds and peak GB at N = 256 and 128), `schedule_coverage`, and top-level `projection` (choice, total hours).
- `run_meta.json` (`status`: COMPLETE, INVALID, BUDGET_STOP or ERROR; pins verified, weights SHA-256, torch, CUDA, GPU, pip freeze, disk before/after extraction, fetch seconds), `SHA256SUMS.txt`, `log_S0.txt`.
- Expected peak memory: about 9.4 GB per gradient window at N = 256 (probe); an out-of-memory error at T = 150 inference or in D is a finding to report, not something to work around on the host.

## Copy back
From `$OUT` only: `results_*.json`, `run_meta.json`, `SHA256SUMS.txt`, `log_*.txt`. Then report the path, the `status` field of `run_meta.json`, `wall_h`, and the SHA-256 of `SHA256SUMS.txt`. Nothing from `$WORK`.
```bash
cd "$OUT" && sha256sum -c SHA256SUMS.txt && python -c "import json; m=json.load(open('run_meta.json')); print(m['status'], round(m['wall_h'], 2))"
```
