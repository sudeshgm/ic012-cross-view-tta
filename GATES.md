# Validity gates

A gate failure makes the run **INVALID** (reported as INCONCLUSIVE, invalid). It is never a KILL and never a GO. Gates G1 to G4 use only arms that involve no adaptation (A0, B) and run before any adaptation arm.

| Gate | Check | Pass condition |
|---|---|---|
| G1 data integrity | Size and SHA-256 of both archives; extracted counts | Both match `PREP_STEPS.md`; 10 DexYCB and 6 Panoptic sequences; after view sampling 4 views each; track and visibility arrays have matching shapes; no NaN in frames |
| G2 cameras | For every sequence, triangulate ground-truth visible tracks from the 4 views under the world-to-camera and the camera-to-world reading of the extrinsics, and reproject | The chosen convention has median reprojection error under 3 px at 256 x 256 on every sequence, and the other convention is worse on every sequence |
| G3 baseline reproduces published numbers | Arm A0 on DexYCB, 4 views, 300 points, mean over the 10 sequences; published MV-TAP Table 2 (4 views): CoTracker3 AJ 38.9, OA 75.1, and CoTracker3 with triangulation AJ 37.8 | A0 AJ within 38.9 +/- 3.0; A0 OA within 75.1 +/- 4.0; B AJ within 37.8 +/- 3.0 |
| G4 Panoptic sanity | Arm A0 on Panoptic, mean over the 6 sequences; the only published number is with 8 views (CoTracker3 AJ 39.6, Table 1) | A0 AJ within 39.6 +/- 6.0 |
| G5 query separation | Static check and unit test: adaptation code reads only frames, camera matrices and benchmark query points; never `trajectory` or `visibility` | Test passes; the same query tensor (hash) is used by every arm |
| G6 adaptation ran | After each adapted sequence | Loss finite at every step; weights differ from the base weights after adaptation (L2 norm of the difference above 0); weights restored bit-exactly (hash) before the next sequence and before the next arm |
| G7 completeness | All 16 sequences, arms A0, B, C, D present with finite AJ and OA; no budget stop; every output file hash matches `SHA256SUMS` | All present |
| G8 environment | Run metadata | Pins from `PREP_STEPS.md` verified at start (commit hashes, weights hash); torch, CUDA, GPU name recorded |

Not a gate but a guard on a positive result (no collapse, `PREREG.md` section 8): the cycle loss can be satisfied by tracks that stop moving or by marking points invisible. A GO is allowed only if arm D keeps occlusion accuracy within 5 points of A0 and its mean per-point path length within 0.8 to 1.25 times that of A0, on both datasets. If the AJ conditions hold but this guard fails the outcome is INCONCLUSIVE (suspected collapse). The guard never turns a failed AJ condition into anything other than KILL.

Optional arm E: if it runs, it should reproduce MV-TAP Table 2 (4 views, DexYCB AJ 40.3 +/- 3.0). A mismatch only removes arm E from the report; it does not invalidate the other arms.

Prior-work position (information only): MV-TAP (arXiv 2512.02006) trains a multi-view tracker and uses triangulation only post hoc; DINO-Tracker (arXiv 2403.14548) adapts a tracker to one monocular video with a temporal cycle and no cameras. Both are covered by arms E and B/C. The published gain of the trained multi-view tracker over CoTracker3 at 4 views on DexYCB is 1.4 AJ (40.3 vs 38.9).
