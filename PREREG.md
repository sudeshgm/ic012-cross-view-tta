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
- Free GPU only, total at most 10 T4-hours, in separate sessions of at most 7.5 hours each: smoke at most 1.0, DexYCB session at most 4.5, Panoptic session at most 4.5. Each script stops by itself at its budget and a stop before the last sequence is INCONCLUSIVE (incomplete).
- Measured so far: one forward-and-backward window (T = 24, 256 queries, 384 x 512) = 1.209 s, 9.39 GB. Cost of one adaptation step on 4 views: C = 8 windows with gradient, D = 4 no-gradient forwards + 4 windows with gradient. Per step about 9.7 s (C) + 6.4 s (D) = 16.1 s; per sequence at S = 50 about 810 s; 16 sequences about 3.6 hours, plus data download, extraction and the inference passes, expected total about 4.5 hours.
- Reduction rule, decided from smoke timing only, before the first full session: if smoke timings project the total of both sessions above 8.0 hours, use the largest S in {40, 30, 20} whose projection is at most 8.0 hours; if S = 20 is still above, also reduce N from 256 to 128. The choice is recorded in `PREREG_ADDENDA.md` before the first full session. No other change of arms, rule or data is allowed.

## 10. Reporting
Commit hashes, hash of this file, gates G1 to G8 with values, per-sequence AJ, `<delta_avg` and OA for every arm, dataset means, paired differences with intervals, `g1`, `g2`, `best_d`, collapse diagnostics, GPU time per session, and the decision with the exact clause of section 8.
