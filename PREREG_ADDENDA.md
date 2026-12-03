# Pre-registration addenda

Dated entries only, each committed before the step it affects. None yet.

## A1 (2 December 2026): adaptation queries, Panoptic sequence list, per-session reduction

Committed before the code that implements it and before any GPU session. It changes no arm, no threshold (5 AJ, 2 AJ, interval rule), no dataset and no budget. `PREREG.md` is not edited; where this entry and section 4 or 11 of `PREREG.md` differ on the three points below, this entry governs. Smoke outputs (S0) are used only for gates, timing and coverage, never for a decision.

**A1.1 Adaptation queries outside the window.** The rule "adaptation queries are the benchmark points whose query time lies inside the window" is replaced by the following, for arms C and D alike (so both adapt on the same points; arm B involves no adaptation).
- Candidates: benchmark points whose query time is below T in at least one view. Per step, in the same generator order as before (window start, permutation of the candidates, permutation of the 16 x 16 grid), the first N = 256 candidates are selected.
- Slot of a selected point in view v: if its benchmark query time in v lies inside the window, the benchmark query (time relative to the window start, x, y); if its query time in v is before or after the window, a query at relative time 0 whose position is the position at the window's first frame of the arm A0 track of that point in v (the unadapted public-weights tracker, already computed for the arm A0 evaluation on the same benchmark queries); if the point is never visible in v (query time T), a grid filler. Remaining slots up to N are grid fillers as before. No ground-truth track or visibility is read.
- Arm A0 is run on every sequence of a session before any adaptation, so the plans are computed after the A0 pass; a plan depends only on the sequence index seed, the benchmark queries and the A0 tracks, and is identical for C and D (hash saved).
- Coverage: for every sequence the number of slots from benchmark queries, from A0 positions and from grid fillers per view, and the number of steps expected to produce an update under the A0 tracks (a proxy using A0 visibility), are written as `schedule_coverage` in the per-sequence output and in the smoke output. They change no setting.
- A sequence on which an adapted arm makes no weight update (every step skipped) fails G6, so the run is INVALID, as written in `GATES.md`.

**A1.2 Panoptic sequence list.** Panoptic stays at 6 sequences. The six sequences of the MVTracker release (the release used by the MV-TAP 4-view evaluation) are listed in `scripts/panoptic_studio_preprocessing.py` of github.com/ethz-vlg/mvtracker as `sequences = ["basketball", "boxes", "football", "juggle", "softball", "tennis"]`. Their directory names inside the archive could not be checked without downloading it. Rule, fixed now:
- Found ids = names of the sequence directories after view sampling, sorted.
- If all six names above are among them, the selected ids are exactly these six (any other directory is ignored); otherwise, if at least six directories exist, the selected ids are the first six found ids in sorted order; with fewer than six directories G1 fails. The method used (`listed` or `sorted_fallback`), the found ids and the selected ids are recorded in G1.
- The loader is run on a folder that contains only the selected sequences (symbolic links), so the sequence index is the position in the sorted selected ids (seeds 1000 + index as before). G1 passes for Panoptic only if the loader sequences equal the selected ids, there are exactly six, and the other G1 checks hold. DexYCB is unchanged: exactly 10 sequences, ids recorded.

**A1.3 Reduction rule, per session.** The reduction rule of section 9 is applied to the sessions as well as to the total: the smoke projection (formula of section 11) is reduced if the total of both sessions exceeds 8.0 hours or if either session alone exceeds 4.5 hours. Order unchanged: the largest S among 40, 30, 20 (N = 256) for which the total is at most 8.0 hours and each session at most 4.5 hours; if S = 20 still exceeds either limit, N = 128 with S = 20. The same S and N apply to every adapted arm and to both datasets. The choice is recorded as a later addendum, before S1, in a line of the form `REDUCTION: S = <S>, N = <N>`; the GPU script runs non-default settings only if such a line for those values exists in `PREREG_ADDENDA.md` at the commit it runs from.

**A1.4 Smoke scope.** In S0, A0 and B also run on all six Panoptic sequences (not only the first), to report the Panoptic G4 value and the coverage of every sequence. S0 is still limited to 1.0 T4-hour.

## A2 (3 December 2026): outcome of the DexYCB gate G3 from smoke v2

Written after smoke S0 v2 (code commit `20bd180218faf08eab7a2951e8424ff03ec2af9e`, GPU time 0.385 h, status COMPLETE). It changes no arm, threshold, band or decision rule, and no code. Smoke outputs are used for gates, timing and coverage only; no result of arms C or D exists.

**A2.1 DexYCB point pool.** Rule fixed beforehand: switch DexYCB to 300 queries drawn only from hand and moving-object tracks if A0 on the hand and moving-object points of the drawn queries is inside both 38.9 +/- 3.0 AJ and 75.1 +/- 4.0 OA. Measured on the 300 points drawn by the unchanged loader (seed 0), 10 sequences, 1304 hand or moving-object points of 3000 (hand 676, moving object 628, static objects 1696; every draw reproduced against the loader). Means over the 10 sequences:
- A0 on the hand and moving-object points: AJ 38.047 (distance to 38.9: 0.853, inside), OA 79.078 (distance to 75.1: 3.978, inside by 0.022), `<delta_avg` 56.53. By class: hand AJ 23.47, moving object AJ 54.63, static objects AJ 99.00.
- A0 on all 300 points (as in v1): AJ 67.694, OA 89.592. The static-object points explain the failure of G3 in v1.
- Pool condition: met.

**A2.2 Post-hoc triangulation (arm B) on the same points.** The band is 37.8 +/- 3.0 AJ.
- B on the hand and moving-object points: AJ 15.612 (distance to 37.8: 22.188, outside); per sequence between 10.3 and 21.6; hand 3.42, moving object 31.12, static objects 95.17; all 300 points 52.300.
- The MV-TAP paper (arXiv 2512.02006) and its released code give no implementable outlier handling for its triangulation baseline: appendix Table 11 names "RANSAC" as an optional toggle, with no residual, iteration count or code. No outlier handling or other change to arm B is added.
- Condition on B: not met.

**A2.3 Consequence.** Under the rule fixed beforehand, a miss of B on the hand and moving-object points means G3 fails whichever pool is used: the DexYCB session would stop with status INVALID at G3 (A0 with the all-track pool: AJ 67.694, OA 89.592, B AJ 52.300, all outside their bands), and IC012 ends INCONCLUSIVE (invalid), never KILL and never GO. Sessions S1 and S2 are not run; no further GPU session is started; no code for the DexYCB pool, fp32 adaptation or loss-scale gating is added to this branch.

**A2.4 Loss scaling (recorded, not applied).**
- Default scaler (initial scale 65536), 12 steps on sequence 0: DexYCB arm C updated 6 and skipped 6, arm D updated 7 and skipped 5; Panoptic arm C updated 6 and skipped 6, arm D updated 7 and skipped 5. Final scales 1024 or 2048 (C), 2048 (D, DexYCB and Panoptic), with 4096 reached in an intermediate step for Panoptic D.
- One-step ladder from the public weights, skipped at initial scale 4096 in 3 of 4 probes (DexYCB C and D, Panoptic C) and not skipped in Panoptic D; not skipped at 256, 16 and 1 in all probes; weight change about 0.05 after one step whenever the step was not skipped. The largest probed value with zero skipped steps across all probes is 256 (values between 256 and 4096 were not probed).
- This would have been the value for a scaler line had a full session been run; none is added.

**A2.5 Timing (information).** Projection at S = 50, N = 256 from v2: DexYCB 2.843 h, Panoptic 1.854 h, total 4.698 h, each session under 4.5 h; no reduction would have been needed. Peak memory about 10.4 GB during adaptation, 12.98 GB for full-length Panoptic inference.
