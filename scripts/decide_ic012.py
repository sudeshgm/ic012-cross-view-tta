#!/usr/bin/env python3
"""Apply PREREG section 8 once to the S1 and S2 outputs (after they are committed under results/).

    python scripts/decide_ic012.py --dexycb results/S1 --panoptic results/S2 --out results/results.json
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ic012.collect import evaluate  # noqa: E402
from ic012.io_utils import write_json  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dexycb", required=True)
    ap.add_argument("--panoptic", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = evaluate({"dexycb": a.dexycb, "panoptic": a.panoptic})
    write_json(a.out, r)
    print(r["decision"]["decision"], "-", r["decision"]["clause"])
