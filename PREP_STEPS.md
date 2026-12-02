# Pinned inputs, environment and ordered run steps

## Data (fetched only on the GPU host; never committed; never copied to the CPU machine)
Source: Hugging Face dataset `ethz-vlg/mv3dpt-datasets`, revision `cccb9128fb95d302c662151e65a09377175c2a3a` (licence field "other": see the original DexYCB and CMU Panoptic Studio terms).

| File | Size (bytes) | SHA-256 (Hugging Face LFS id) | Content |
|---|---|---|---|
| `dex-ycb-multiview.tar.gz` | 1,232,721,722 | `acfa2da23c6638b6a4871f001945d3e5eeaae2788f8b2bf2a3cb9db2d4b9105b` | DexYCB: 10 labelled sequences, 8 cameras, about 25 frames each |
| `panoptic-multiview.tar.gz` | 7,743,808,833 | `a62a52010f679f942902083b8ecdd98fcf127ec2def4cb5074117252df0c86a8` | Panoptic Studio: 6 labelled sequences, 31 cameras, 150 frames each |

The depth archives (`*--dust3r-depth`) and all Kubric archives are not used. The GPU job verifies size and SHA-256 after download and again after extraction (file count, per-sequence shapes). Both datasets have ground-truth 2D tracks and visibility per view, used only for evaluation.

## Code and models (pulled at run time on the GPU host; never committed)
| Component | Pin | Licence |
|---|---|---|
| MV-TAP code (data loaders, view-sampling scripts, `eval_batch` metric, released checkpoint) | `github.com/cvlab-kaist/MV-TAP` commit `b248aea43dd04c79679563abb44bb6bd914e1224` | MIT |
| CoTracker3 offline code | `github.com/facebookresearch/co-tracker` commit `82e02e8029753ad4ef13cf06be7f4fc5facdda4d`, loaded with `torch.hub.load("facebookresearch/co-tracker:82e02e8029753ad4ef13cf06be7f4fc5facdda4d", "cotracker3_offline")` | CC-BY-NC 4.0 (code and weights) |
| CoTracker3 weights | `facebook/cotracker3` (Hugging Face revision `bf55ea50d4390e1820a267f131cd6587240fb2c5`), `scaled_offline.pth`; record its SHA-256 in the run metadata | CC-BY-NC 4.0 |
| MV-TAP weights (arm E only) | the checkpoint linked in the MV-TAP README (a shared-drive file); record size and SHA-256. If it cannot be fetched, arm E is skipped and reported as not run | see MV-TAP repository |

Our code reuses the MV-TAP loaders and metric unchanged (MIT). No CoTracker3 source file is copied into this repository.

## Evaluation protocol (follows the MV-TAP reference evaluation)
- 4 camera views per sequence chosen by farthest-point sampling of camera centres (`scripts/sample_dexycb_views.py --method fps --num-views 4`, `scripts/sample_panoptic_views.py --method fps --num-views 4`).
- 300 query points per sequence as drawn by the loader (`num_points=300`), after `torch.manual_seed(0)` immediately before each sequence is loaded; the query ids, times and positions are saved and the same queries feed every arm.
- Frames resized to 256 x 256 by the loader; the tracker input is the 256 x 256 video resampled bilinearly to 384 x 512 (the setting already run in the timing probe; the MV-TAP evaluation of CoTracker3 is the reference, and gate G3 decides whether this setting reproduces it); the metric uses `eval_batch` at 256 x 256 with `vis * conf > 0.6`.
- AJ, `<delta_avg` and OA are computed per sequence over all 4 views pooled, then averaged over sequences.

## Environment
- GPU stage: a free 16 GB T4 host, current PyTorch image (CoTracker3 forward and backward already run there: T = 24 frames, 256 queries, 384 x 512, 4 iterations, mixed precision: 1.209 s and 9.39 GB peak per step; T = 48 runs out of memory). Extra packages: `mediapy`, `imageio`, `einops`. Exact `pip freeze`, torch and CUDA versions written to the run metadata.
- CPU stage: Python 3.10+ with numpy (and scipy). CPU-only PyTorch may be used for unit tests of the geometry code. No data, no GPU, no weights on the CPU machine.

## Ordered steps (branch `cpu-agent`; `main` carries only the draft documents)
1. Finish the code and the unit tests on CPU: camera-convention check, weighted DLT triangulation, projection, the two losses, window sampling, bootstrap, the decision function (a test for every branch of `PREREG.md` section 8), static check that the adaptation code never reads ground-truth tracks or visibility.
2. Freeze `PREREG.md`: copy the final draft without the DRAFT banner, commit, record the commit hash and the SHA-256 of the file in `PREREG.freeze` in a follow-up commit. Nothing about any arm result exists at this point.
3. GPU smoke (at most 1 GPU-hour): fetch both datasets, run gates G1 to G4 on all DexYCB sequences (A0 and B only), run 3 adaptation steps of arms C and D on one DexYCB and one Panoptic sequence, measure seconds per step and peak memory, and test full-length (T = 150) inference. Dated entries in `PREREG_ADDENDA.md`, written before step 4, record any code fix.
4. GPU session 1: DexYCB, all arms (budget in `LAUNCH_PACKET.md`). Gates G1 to G4 run first inside the session; if one fails the session stops and writes `status: INVALID`.
5. GPU session 2: Panoptic, all arms. Optional arm E in each session (inference only).
6. CPU: merge per-sequence outputs, check hashes, run the gates, apply `PREREG.md` section 8 once, write `RESULTS.md` and `results/results.json`.

## Rules
- Free compute only. If the measured time per step projects over the budget, reduce steps and queries by the rule in `PREREG.md` section 9, before session 1; never extend the budget.
- Run each arm once per sequence. A crashed run is repeated with identical settings; a completed run is never repeated or re-seeded.
- Kill rules are applied as written; a KILL is reported plainly.
- No dataset files, frames, weights, or NC-derived files are committed; only code, id lists, per-sequence summary numbers and results.
