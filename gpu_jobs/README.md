**Status (addendum A2, 3 Dec 2026): sessions S1 and S2 are not to be run. Gate G3 on DexYCB is pre-determined to fail; the outcome is INCONCLUSIVE (invalid). The specs below are kept as a record.**

# GPU job specifications

Three sessions, run in this order, each a single command of `scripts/gpu_ic012.py` at a pinned commit of this repository. Free T4 compute only.

| Order | Spec | Session | Budget (T4-hours, enforced by the script) | Earliest start |
|---|---|---|---|---|
| 1 | `S0_smoke.md` | smoke: fetch both datasets, gates G1/G2 on both, A0+B on all sequences of both datasets (G3, G4 values, full-length inference on Panoptic), schedule coverage, timing of 3 steps of C and D per dataset | 1.0 | as soon as free quota allows |
| 2 | `S1_dexycb.md` | DexYCB, all arms, 10 sequences | 4.5 | 2026-12-05 05:30 IST (free weekly quota refresh), and after S0 is reviewed |
| 3 | `S2_panoptic.md` | Panoptic, all arms, 6 sequences | 4.5 | 2026-12-05 05:30 IST, after S1 |

Code commit for all sessions (includes addendum A1; PREREG.md unchanged): `20bd180218faf08eab7a2951e8424ff03ec2af9e` (addendum A1 of 2 Dec 2026 is in `PREREG_ADDENDA.md`; PREREG.md frozen at `8f2af7a97833032be7bd1ce0cd08ccf73248c2e3`, SHA-256 `96b6ec1ad55466601b0946ad8942b7445e9abab2ee501d9ee666aa326026c3e5`). If the smoke leads to a dated entry in `PREREG_ADDENDA.md` (a `REDUCTION: S = .., N = ..` line from the reduction rule, or a code fix), S1 and S2 use the later commit named with that entry instead; nothing else changes.

Common rules
- Host: one NVIDIA T4 16 GB, CUDA PyTorch preinstalled (Python >= 3.10), internet access, at least 13 GB RAM. Set the platform session limit above the budget (for example 5 h for S1/S2, 1.5 h for S0); the script stops itself at the budget and still writes its outputs.
- Scratch disk (`--work`): S0 >= 22 GB free, S1 >= 5 GB, S2 >= 20 GB. Data, clones and weights live only there; nothing from it is copied back.
- Output dir (`--out`): an empty directory per session. Copy back **only** `results_*.json`, `run_meta.json`, `SHA256SUMS.txt` and `log_*.txt` from it. Never copy data, frames or weights.
- Run each session once. A crashed run (`status: ERROR` or the host died) is repeated with the identical command and commit into a fresh output dir; a completed run, an `INVALID` run or a `BUDGET_STOP` run is never repeated.
- No paid compute, no paid API. If the free quota is not enough for a session, do not start it.
