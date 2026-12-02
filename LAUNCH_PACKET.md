# Launch packet (one page)

**Idea:** adapt a feed-forward point tracker (CoTracker3) to each calibrated multi-view sequence at test time with a loss that makes each view's tracks agree with the triangulation of the other views' tracks (cross-view cycle consistency), with no labels or depth.

**Why it could fail:** the trained multi-view tracker MV-TAP gains only 1.4 AJ over CoTracker3 at 4 views on DexYCB (40.3 vs 38.9), so the headroom for an unsupervised per-sequence adaptation may be below the 5 AJ bar; or adaptation alone (arm C) gives the same gain; or the loss is satisfied by collapsed tracks.

**Arms:** A0 CoTracker3; B post-hoc triangulation; C monocular temporal-cycle adaptation; D CV-TTA; optional E MV-TAP. Fixed settings: 50 Adam steps, learning rate 1e-5, window of at most 24 frames, 256 adaptation queries (`PREREG.md` sections 3 and 4).

**Data:** DexYCB 10 sequences and Panoptic Studio 6 sequences (MVTracker release, 4 views by farthest-point sampling, 300 queries). Archives 1.23 GB and 7.74 GB: downloaded only on the GPU host. Nothing is downloaded to the CPU machine.

**Licences:** CoTracker3 CC-BY-NC 4.0; benchmark release (TAPVid-MV / MVTracker data) non-commercial, no derivatives; DexYCB and CMU Panoptic Studio research use only; MV-TAP code MIT. Repository: own code, fixed id lists, summary numbers only.

**Rule (`PREREG.md` section 8):** GO if D beats A0 by at least 5 AJ with a 95% interval above 0 and beats the better of B and C by at least 2 AJ, on both datasets, with no collapse. KILL if D beats A0 by less than 5 AJ on both datasets, or beats the better of B and C by less than 2 AJ on both. Otherwise INCONCLUSIVE with the reason. Gate failure is INVALID, never KILL.

## Compute plan (free GPU only, at most 10 T4-hours in total)
| Session | Content | Expected | Budget |
|---|---|---|---|
| S0 smoke | both datasets fetched, gates G1 to G4 on DexYCB (A0, B), 3 adaptation steps on one sequence of each dataset, timing and memory, full-length inference test | 0.6 h | 1.0 h |
| S1 DexYCB | gates first; A0, B, C, D (and E) on 10 sequences | 2.6 h | 4.5 h |
| S2 Panoptic | gates first; A0, B, C, D (and E) on 6 sequences | 2.1 h | 4.5 h |
Sessions stay below 7.5 hours; per-sequence results are written as they finish. Reduction rule if the smoke projects above 8 hours: `PREREG.md` section 9.

## CPU stage (what runs without a GPU)
Write and unit-test the geometry (DLT, projection, camera-convention check), the two losses on synthetic data, the bootstrap, all gates that read outputs, and the decision function; merge the per-sequence outputs from the GPU sessions, verify hashes, apply the rule once, write `RESULTS.md` and `results/results.json`.

## GPU job outline (self-contained script, one per session)
1. Verify pins and hashes; fetch archives; extract; sample views; load with the MV-TAP loaders under the fixed seeds.
2. Run gates G1 to G4 (A0 and B only); stop with `status: INVALID` if one fails.
3. For each sequence: A0, B; then C and D from restored base weights (hash checked), each with the fixed settings; D+tri; optional E; write one JSON record per sequence with AJ, `<delta_avg`, OA, path length ratio, seconds, loss curve.
4. Write `run_meta.json` (pins, versions, timings, status) and `SHA256SUMS.txt`.
