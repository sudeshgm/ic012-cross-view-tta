# S1 DexYCB (budget 4.5 T4-hours)

Full session for DexYCB (10 sequences, 4 views, 300 queries): arms A0, B, C, D, D+tri, optional E. Earliest start 2026-12-05 05:30 IST (free weekly quota refresh), and only after S0 has been reviewed. Scratch disk >= 5 GB.

## Setup (identical for every session)
```bash
export WORK=/path/to/scratch/ic012_work      # large scratch disk, see disk needs above
export OUT=/path/to/outputs/ic012_out_S1      # empty; only this is copied back
git clone "$REPO_URL" ic012_repo   # REPO_URL: the public repository that holds this file
cd ic012_repo
git checkout 24a22cdddbe971174ce65666a204fcedb6a37544
git rev-parse HEAD                            # must print 24a22cdddbe971174ce65666a204fcedb6a37544
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h "$(dirname "$WORK")"
```

## Pins (verified by the script; a mismatch stops it)
| Item | Pin |
|---|---|
| This repository | `24a22cdddbe971174ce65666a204fcedb6a37544` |
| MV-TAP code (loaders, view samplers, `eval_batch`) | github.com/cvlab-kaist/MV-TAP `b248aea43dd04c79679563abb44bb6bd914e1224` |
| CoTracker3 code | github.com/facebookresearch/co-tracker `82e02e8029753ad4ef13cf06be7f4fc5facdda4d` (torch.hub, local checkout) |
| CoTracker3 weights | Hugging Face `facebook/cotracker3` revision `bf55ea50d4390e1820a267f131cd6587240fb2c5`, `scaled_offline.pth` (SHA-256 recorded) |
| Data | Hugging Face dataset `ethz-vlg/mv3dpt-datasets` revision `cccb9128fb95d302c662151e65a09377175c2a3a`: `dex-ycb-multiview.tar.gz` 1,232,721,722 B sha256 `acfa2da23c6638b6a4871f001945d3e5eeaae2788f8b2bf2a3cb9db2d4b9105b`; `panoptic-multiview.tar.gz` 7,743,808,833 B sha256 `a62a52010f679f942902083b8ecdd98fcf127ec2def4cb5074117252df0c86a8` |
| Extra pip packages (installed by the script) | mediapy, imageio, einops, huggingface_hub (+ gdown for arm E) |

The script clones the two code repositories into `$WORK`, downloads the weights and the archive(s) into `$WORK`, checks size and SHA-256, extracts, deletes the archive from `$WORK`, samples 4 views by farthest-point sampling, and loads the sequences with `torch.manual_seed(0)` before each load.

## Command
```bash
python scripts/gpu_ic012.py --session S1 --work "$WORK" --out "$OUT" --arm-e 2>&1 | tail -n 200
```
Budget: 4.5 T4-hours, enforced by the script from its own start; expected about 2.6 h. Do not pass `--steps` or `--n-adapt` unless a dated `PREREG_ADDENDA.md` entry at the commit used says so (the script refuses unless a line `REDUCTION: S = <S>, N = <N>` for exactly those values is in `PREREG_ADDENDA.md` at that commit). `--arm-e` is optional (released MV-TAP weights from a shared-drive link, inference only, run after all other arms; if the fetch fails the session continues and records arm E as not run).

## What it does
1. Pins, weights, the DexYCB archive (size and SHA-256), extraction, view sampling.
2. Select sequences (addendum A1.2; Panoptic: the six listed ids), load all 10 sequences (`torch.manual_seed(0)` before each); G1 and G2. On failure: `status: INVALID`, stop.
3. A0 and B on every sequence; then G3 (A0 AJ 38.9 +/- 3.0, A0 OA 75.1 +/- 4.0, B AJ 37.8 +/- 3.0). On failure: `status: INVALID`, stop (no adaptation runs).
4. Per sequence: C, then D (and D+tri), each 50 Adam steps from the restored public weights (hash checked before and after), 24-frame windows, one view graph in memory at a time; the per-sequence JSON is rewritten after each arm.
5. Optional arm E on every sequence.
6. Budget check before every unit of work; a stop writes `status: BUDGET_STOP` (the outcome is then INCONCLUSIVE; do not rerun).

## Expected outputs in `$OUT`
- `results_dexycb_00.json` ... `results_dexycb_09.json`: AJ, `<delta_avg`, OA, path length per arm; loss curves, step seconds, weight change, restore-hash checks, query and schedule hashes.
- `results_gates_dexycb.json` (G1, G2, G3 values), `run_meta.json` (`status` COMPLETE expected), `SHA256SUMS.txt`, `log_S1.txt`.

## Copy back
From `$OUT` only: `results_*.json`, `run_meta.json`, `SHA256SUMS.txt`, `log_*.txt`. Then report the path, the `status` field of `run_meta.json`, `wall_h`, and the SHA-256 of `SHA256SUMS.txt`. Nothing from `$WORK`.
```bash
cd "$OUT" && sha256sum -c SHA256SUMS.txt && python -c "import json; m=json.load(open('run_meta.json')); print(m['status'], round(m['wall_h'], 2))"
```
