# Cross-view cycle-consistency test-time adaptation of a point tracker (CV-TTA)

**Status:** the pre-registration is `PREREG.md` (draft until a freeze commit is recorded on `cpu-agent`). Code, GPU job specs, outputs and results live on branch `cpu-agent`.

## Question
A feed-forward 2D point tracker (CoTracker3, public weights) is run independently on each camera of a calibrated multi-view video. Cameras are known. For each sequence, can a few unsupervised gradient steps that enforce **cross-view geometric cycle consistency** improve the tracker on that sequence? The loss, for each view v:

1. track a set of query points in every view;
2. triangulate each query from the tracker's own tracks in the other views (leave view v out), using the known cameras, with visibility-weighted DLT;
3. project the 3D point into view v;
4. penalise the distance between that projection and the tracker's own track in view v (Huber loss).

No labels, no depth, no ground-truth tracks are used. The adapted weights are discarded after each sequence.

## What is compared (see `PREREG.md`)
| Arm | Description |
|---|---|
| A0 | CoTracker3 offline, public weights, no adaptation |
| B | A0 followed by post-hoc multi-view triangulation (fix for each point from the other views' tracks) |
| C | monocular temporal-cycle test-time adaptation, per view (forward then backward in time, no other views; in the style of single-video test-time tracker training) |
| D | CV-TTA (the loss above) |
| E (optional) | released multi-view tracker MV-TAP, no adaptation |

Metric: Average Jaccard (AJ) on the real multi-view benchmarks DexYCB (10 sequences) and CMU Panoptic Studio (6 sequences), 4 camera views per sequence, with per-dataset paired bootstrap intervals; occlusion accuracy (OA) is reported to detect collapse.

## Files
- `PREREG.md`: pre-registration (arms, fixed hyper-parameters, metric, statistics, GO / KILL / INCONCLUSIVE rule).
- `PREP_STEPS.md`: pinned data, code and models, environment, ordered run steps.
- `GATES.md`: validity gates (a gate failure means the run is invalid, never a KILL).
- `LAUNCH_PACKET.md`: one-page summary, compute plan with per-session budgets, CPU-stage and GPU-stage outline.
- `ic012/`: geometry (camera convention, weighted DLT, projection), window and query schedule, losses C and D, adaptation, gates, bootstrap, decision rule, session logic.
- `scripts/gpu_ic012.py`: one GPU session (S0 smoke, S1 DexYCB, S2 Panoptic); `scripts/decide_ic012.py`: applies the decision rule to the session outputs.
- `tests/`: CPU unit tests on synthetic cameras and fake trackers (`python -m pytest`).
- `gpu_jobs/`: self-contained GPU job specifications.

## Data, weights and licences
Dataset files, frames, model weights and any file derived from them are **not** in this repository: only our code, fixed id lists, and summary numbers. CoTracker3 weights and code are CC-BY-NC 4.0; the benchmark archives come from the MVTracker release (the DexYCB and CMU Panoptic Studio licences apply: research use only). All use here is non-commercial research.
