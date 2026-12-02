# Pre-registration: cross-view cycle-consistency test-time adaptation (CV-TTA) of CoTracker3

**DRAFT. Not frozen.** The draft becomes binding only through a freeze commit that records this file's SHA-256 (`PREP_STEPS.md`, step 2). After the freeze the file is never edited; a real gap is handled only by a dated entry in `PREREG_ADDENDA.md`, committed before the step it affects.

## 1. Claim
On multi-view videos with known cameras, a few unsupervised gradient steps of a cross-view cycle-consistency loss, applied per sequence to CoTracker3, improve its tracking by a field-meaningful margin, and the gain comes from the cross-view geometry rather than from adaptation alone or from post-hoc triangulation.

## 2. Data
- DexYCB (10 labelled sequences, about 25 frames, 8 cameras) and CMU Panoptic Studio (6 labelled sequences, 150 frames, 31 cameras), from the MVTracker release. The two benchmarks have fewer labelled sequences than the 20 each first considered; all labelled sequences are used.
- 4 views per sequence by farthest-point sampling of camera centres; 300 query points per sequence from the MV-TAP loader (`torch.manual_seed(0)` before each load); queries identical for every arm. Details and pins: `PREP_STEPS.md`.
- All 16 sequences are evaluation sequences. There is no development split and no label is used to choose anything; every hyper-parameter below is fixed in advance and never tuned.

## 3. Arms
- **A0**: CoTracker3 offline, public weights, no adaptation.
- **B**: A0, then post-hoc triangulation: for every point and frame, weighted DLT over the views where predicted visibility `vis * conf` > 0.6 (at least 2 views), reprojected into all views; points with fewer than 2 confident views keep the A0 track. Visibility is that of A0.
- **C**: monocular temporal-cycle adaptation, each view on its own (no other view, no camera). Loss per view: track the queries forward over the window, take the position at the last frame, track it backward over the time-reversed window from that point, and penalise the distance between the backward track at the query time and the query position (Huber), averaged over points whose forward visibility at the last frame is above 0.5.
- **D (the method)**: CV-TTA. Loss per view v and window: track the queries in all views (current weights, no gradient) to obtain targets; for each v, triangulate every query track at every frame from the other views (weighted DLT, weights = visibility indicator `vis * conf` > 0.6, at least 2 other confident views, and view v itself confident), project into view v, and penalise the Huber distance to the tracker's own track in v computed with gradient. Gradients are accumulated view by view (one view's graph in memory at a time). Requires at least 8 valid point-frames per view per step, otherwise that view is skipped for the step.
- **E (optional, reported, not in the decision rule)**: released MV-TAP weights, no adaptation.
- Secondary report only: D followed by post-hoc triangulation ("D+tri").

Arms C and D share every fixed setting of section 4. Per-sequence adaptation starts from the public weights and the adapted weights are discarded afterwards.

## 4. Fixed adaptation settings (not tuned)
- Optimiser Adam (betas 0.9, 0.999, no weight decay), learning rate 1e-5, all CoTracker3 parameters trainable, model in train mode, mixed precision (fp16 autocast), 4 refinement iterations.
- Steps per sequence S = 50 (may be reduced only by section 9).
- Window: each step uses one window of W = min(24, T) consecutive frames, the same frames in every view, start drawn uniformly at random from the valid starts with `torch.manual_seed(1000 + sequence index)`. (A longer window does not fit in 16 GB.)
- Adaptation queries per step: N = 256 points, formed from the benchmark query points whose query time lies inside the window (position and time are inputs, never labels), topped up by a regular grid on the first window frame if fewer than 256 are available; selection by the same seed.
- Huber loss with delta 1.0 on pixel coordinates at 256 x 256 resolution.
- After adaptation, inference is a no-gradient pass over the full sequence for all 300 evaluation queries, identical to A0.
- Only seeds are `1000 + sequence index` (window and query selection) and `0` (view sampling, query draw, bootstrap).
- Exact procedures for these settings (window and query selection, both losses, mixed precision, restoring weights): section 11.

## 5. Metrics
Per sequence, with the MV-TAP `eval_batch` metric (256 x 256, views pooled): Average Jaccard AJ (0 to 100), `<delta_avg`, and occlusion accuracy OA. Dataset score of an arm = mean over its sequences. Collapse diagnostics for D and C: change in OA versus A0 and the ratio of mean per-point path length (predicted tracks, visible ground-truth points) to that of A0.

## 6. Statistics
Per dataset, paired differences per sequence; 95% confidence interval by percentile bootstrap over sequences (10,000 draws, `numpy.random.default_rng(0)`, resampling sequences with replacement). Datasets are reported separately; there is no pooling. With 10 and 6 sequences the intervals are wide; that is accepted and reported.

## 7. Validity
`GATES.md`, gates G1 to G8. A gate failure gives INCONCLUSIVE (invalid), never KILL.

## 8. Decision rule (applied once, after the gates pass)
For each dataset d (DexYCB, Panoptic), with all means in AJ points:
- `g1_d` = mean(D) - mean(A0), with its bootstrap interval `[lo1_d, hi1_d]`.
- `best_d` = the better of B and C by dataset mean AJ (ties go to B); `g2_d` = mean(D) - mean(best_d).
- `P1_d`: `g1_d >= 5.0` and `lo1_d > 0`.
- `P2_d`: `g2_d >= 2.0`.

**GO**: P1 and P2 hold on both datasets, and the no-collapse guard of `GATES.md` passes on both datasets.

**KILL**: `g1_d < 5.0` on both datasets, **or** `g2_d < 2.0` on both datasets (the method fails to beat CoTracker3 by 5 AJ on both datasets, or fails to beat the better of triangulation and monocular-cycle adaptation by 2 AJ on both datasets).

**INCONCLUSIVE**: everything else, for a reason that is stated: mixed result across the two datasets (a condition fails on one dataset only), `g1_d >= 5.0` with `lo1_d <= 0` (noise), a failed no-collapse guard with the AJ conditions met, or an invalid gate.

Neither KILL clause can be turned into something else by a later sensitivity analysis. Reported sensitivities (not decisive): per-sequence table; leave-one-sequence-out; D+tri; arm E and `mean(D) - mean(E)` per dataset; results for A0, B, C, D with OA and `<delta_avg`.

## 9. Compute and the reduction rule
- Free GPU only, total at most 10 T4-hours, in separate sessions of at most 7.5 hours each: smoke at most 1.0, DexYCB session at most 4.5, Panoptic session at most 4.5. Each script stops by itself at its budget and a stop before the last sequence is INCONCLUSIVE (incomplete). Any budget stop in S1 or S2 makes the outcome INCONCLUSIVE (incomplete); it is never KILL or GO.
- Measured so far: one forward-and-backward window (T = 24, 256 queries, 384 x 512) = 1.209 s, 9.39 GB. Cost of one adaptation step on 4 views: C = 8 windows with gradient, D = 4 no-gradient forwards + 4 windows with gradient. Per step about 9.7 s (C) + 6.4 s (D) = 16.1 s; per sequence at S = 50 about 810 s; 16 sequences about 3.6 hours, plus data download, extraction and the inference passes, expected total about 4.5 hours.
- Reduction rule, decided from smoke timing only, before the first full session: if smoke timings project the total of both sessions above 8.0 hours, use the largest S in {40, 30, 20} whose projection is at most 8.0 hours; if S = 20 is still above, also reduce N from 256 to 128. The choice is recorded in `PREREG_ADDENDA.md` before the first full session. No other change of arms, rule or data is allowed.

## 10. Reporting
Commit hashes, hash of this file, gates G1 to G8 with values, per-sequence AJ, `<delta_avg` and OA for every arm, dataset means, paired differences with intervals, `g1`, `g2`, `best_d`, collapse diagnostics, GPU time per session, and the decision with the exact clause of section 8.

## 11. Implementation details (fixed before the freeze)
These fill gaps in sections 2 to 9; they change no arm, threshold, dataset or budget. Code: `ic012/` and `scripts/gpu_ic012.py` at the freeze commit.

**Data and queries.**
- Sequence index = position of the sequence in the MV-TAP loader order (sorted directory names), 0 to 9 for DexYCB and 0 to 5 for Panoptic. The farthest-point view sampler of MV-TAP is deterministic (its first camera is the one farthest from the centroid); seed 0 has no effect there.
- The loader's queries are per view: for point n in view v, `(t, x, y)` with t = first frame where the point is visible in v, or t = T if it is never visible in v. Every arm feeds each view its own queries; t is clamped to T - 1 for the tracker (the metric excludes t = T). The SHA-256 of the query tensor is saved per sequence and per arm (G5).
- Tracker input: the 256 x 256 frames resized bilinearly (align_corners) to 384 x 512; queries and outputs are scaled by (511/255, 383/255) and back. Visibility used everywhere is the product `vis * conf` of the tracker outputs.
- CoTracker3 is built with `torch.hub.load(<git checkout of the pinned commit>, "cotracker3_offline", source="local", pretrained=False)` and loaded with `scaled_offline.pth` downloaded at the pinned Hugging Face revision (same code and weights as the pinned hub string; its SHA-256 is recorded).

**Window and adaptation queries (one plan per step, shared by C and D).**
- A `torch.Generator` seeded with `1000 + sequence index`; per step, in this order: window start = `randint(0, T - W + 1)`; a random permutation of the candidate points; a random permutation of the 16 x 16 grid. Candidates = benchmark points whose query time lies in `[start, start + W)` in at least one view; the first N = 256 of the permutation are selected. In view v the slots hold the selected points whose query time in v lies in the window (time made relative to the window start), then grid points (16 x 16 pixel centres on the first window frame, taken in the permuted order) up to N. A point keeps its benchmark index in every view; grid points have no index and are never matched across views. The plan list for a sequence is computed once; C and D use the identical plans (hash saved).

**Arm C (loss and gradient).**
- Per view: forward pass over the window; valid points = `vis * conf` at the last window frame > 0.5; backward-in-time pass on the time-reversed window queried at frame 0 with the last-frame positions; loss = mean over valid points of the Huber distance (delta 1.0, summed over x and y) between the backward track at the reversed query time and the query position. Both passes carry gradient. To keep one graph in memory, the gradient is computed exactly in three passes: (1) forward without gradient to get the last-frame positions p and the valid set; (2) the backward pass from p as a leaf with gradient, backpropagate the loss (this gives the parameter gradient of pass 2 and dL/dp); (3) forward again with gradient and backpropagate dL/dp through the last-frame positions. Each view's loss is divided by the number of views with at least one valid point; a view with none is skipped; if all views are skipped the step makes no update.

**Arm D (loss and gradient).**
- Targets for the step are computed first, without gradient, from the current weights for all 4 views. For view v and each slot holding a benchmark point, at each window frame: weights of the other views = indicator (`vis * conf` > 0.6 for the same point in that view); valid if at least 2 other views have weight 1, view v's own no-gradient `vis * conf` > 0.6. Weighted DLT in float64 over the other views, projection into view v. Loss of view v = mean over its valid point-frames of the Huber distance (delta 1.0, summed over x and y) between its own track computed with gradient and the projection; backpropagated before the next view's pass (one view graph at a time) and divided by the number of views with at least 8 valid point-frames; other views are skipped; if all are skipped the step makes no update.

**Optimisation.**
- fp16 autocast with `torch.amp.GradScaler` (default settings); a step whose scaled gradients are not finite is skipped by the scaler and counted. G6 "loss finite" refers to the unscaled loss of every step that has a loss. TF32 is disabled. A fresh Adam state for every sequence and arm. Before each adapted arm and after it, the public weights are loaded from a CPU copy and the SHA-256 of the full state dict is checked against the base hash.
- After adaptation the model is put in eval mode and inference is the same full-sequence no-gradient pass as A0 (all T frames in one call, 300 queries, 4 iterations). All tracker inference passes (A0, B, C, D, D+tri) run under the same fp16 autocast as the adaptation.

**Arm B and D+tri.** For every point and frame with at least 2 views where `vis * conf` > 0.6: DLT in float64 with indicator weights over those views; the reprojection replaces the track in all 4 views. Other point-frames keep the input track; visibility is unchanged.

**Gates.**
- G1 counts the sequences found by the loader in the view-sampled folder; shapes: video (4, T, 3, 256, 256), tracks (4, T, N, 2), visibility (4, T, N), queries (4, N, 3).
- G2 per dataset: ground-truth points visible in at least 2 views are triangulated (weights = ground-truth visibility) under each reading of the extrinsics; error = median reprojection distance over the visible observations. The chosen reading is the one with the lower median over the dataset's sequences; G2 passes if the chosen reading is below 3 px on every sequence and the other is worse on every sequence. The chosen reading is used for B, D and D+tri.
- Within a session: load all sequences, G1, G2, then A0 and B on every sequence, then G3 (S1) or G4 (S2), and only then C and D. A failure writes `status: INVALID` and stops.

**Metrics and the no-collapse guard.**
- AJ, `<delta_avg` and OA (in percent) from MV-TAP `eval_batch` with `vis * conf` passed as visibility and ones as confidence (it thresholds the product at 0.6).
- Path length of an arm on a sequence: for each view and point, the sum of the predicted displacement over consecutive frame pairs where the ground-truth point is visible in both frames; mean over view-point pairs with at least one such pair. The guard on dataset d uses dataset means: `|mean OA(D) - mean OA(A0)| <= 5.0` points and `0.8 <= mean path(D) / mean path(A0) <= 1.25` (bounds inclusive). The same diagnostics are reported for C.

**Statistics.** For each dataset and each paired difference a fresh `numpy.random.default_rng(0)`; indices drawn in one call `integers(0, n, size=(10000, n))`; interval = `numpy.percentile` (default linear method) at 2.5 and 97.5 of the resampled means. Thresholds are inclusive as written (`g1_d >= 5.0`, `g2_d >= 2.0`, `lo1_d > 0`).

**Decision procedure.** Applied once to the S1 and S2 outputs (smoke outputs are never used): (1) any budget stop or missing sequence or arm: INCONCLUSIVE (incomplete); (2) any failed gate G1 to G8: INCONCLUSIVE (invalid); (3) KILL if a KILL clause of section 8 holds; a KILL clause holds only when it fails on both datasets; (4) GO if P1 and P2 hold on both datasets and the guard passes on both; (5) otherwise INCONCLUSIVE with every applicable reason (suspected collapse, noise on a dataset, mixed: a condition fails on one dataset only).

**Budget and reduction rule.** Each script checks the elapsed session time (from script start, including download) before every unit of work (A0 and B of a sequence, an adapted arm, each adaptation step, arm E) and stops if the elapsed time plus the longest earlier duration of that unit exceeds the session cap; it then writes `status: BUDGET_STOP`, `run_meta.json` and `SHA256SUMS.txt`. Arm E runs after all decision arms of the session, so it cannot use budget needed by them. Smoke projection for dataset d with n_d sequences: `hours_d(S, N) = (fetch_d + load_d + n_d x (S x (c_d + d_d) + 3 x a_d)) / 3600`, where c_d and d_d are the median seconds per step of C and D on the smoke sequence of d (steps 2 and 3 at N = 256; one step at N = 128), a_d is the median seconds of A0 plus B per sequence, and fetch_d, load_d are the measured download, extraction, view-sampling and loading times; the rule of section 9 is applied to `hours_dexycb + hours_panoptic`.

**Outputs.** Per session: `results_<dataset>_<index>.json` (rewritten as each arm finishes), `results_gates_<dataset>.json`, `results_smoke.json` (S0), `run_meta.json` (pins, versions, `pip freeze`, timings, status), `SHA256SUMS.txt`, `log_<session>.txt`.
