import json
import math
import os

from ic012 import gates
from ic012.io_utils import write_sha256sums, check_sha256sums
from synth import make_batch


def test_g1_sequence_and_dataset():
    b = make_batch(T=5, N=10)
    s = gates.g1_sequence(b)
    assert s["ok"]
    name, size, sha = gates.ARCHIVES["panoptic"]
    assert gates.g1_dataset({"size": size, "sha256": sha}, [s] * 6, "panoptic")["ok"]
    assert not gates.g1_dataset({"size": size, "sha256": sha}, [s] * 10, "panoptic")["ok"]
    assert not gates.g1_dataset({"size": size - 1, "sha256": sha}, [s] * 6, "panoptic")["ok"]
    b["video"][0, 0, 0, 5, 5] = float("nan")
    assert not gates.g1_sequence(b)["ok"]


def test_g3_g4_bands():
    assert gates.g3(38.9, 75.1, 37.8)["ok"]
    assert gates.g3(41.9, 71.1, 34.8)["ok"]
    assert not gates.g3(42.0, 75.1, 37.8)["ok"]
    assert not gates.g3(38.9, 70.0, 37.8)["ok"]
    assert not gates.g3(38.9, 75.1, 34.7)["ok"]
    assert gates.g4(33.6)["ok"] and not gates.g4(33.5)["ok"]


def _row(ok=True):
    m = dict(AJ=40.0, OA=75.0)
    ad = dict(loss_finite=True, weight_l2_diff=1e-3 if ok else 0.0, restore_hash_ok=True)
    return dict(arms=dict(A0=m, B=m, C=m, D=m), adapt=dict(C=ad, D=ad), query_hash=dict(A0="h", B="h", C="h", D="h"))


def test_g5_g6_g7():
    assert gates.g5([_row()]) and not gates.g5([dict(_row(), query_hash=dict(A0="h", C="x"))])
    assert gates.g6([_row()]) and not gates.g6([_row(ok=False)])
    rows = {"dexycb": [_row()] * 10, "panoptic": [_row()] * 6}
    assert gates.g7(rows, True, False)
    assert not gates.g7(rows, True, True)
    assert not gates.g7(rows, False, False)
    assert not gates.g7({"dexycb": [_row()] * 9, "panoptic": [_row()] * 6}, True, False)
    bad = _row()
    bad["arms"] = dict(bad["arms"], D=dict(AJ=math.nan, OA=1.0))
    assert not gates.g7({"dexycb": [_row()] * 9 + [bad], "panoptic": [_row()] * 6}, True, False)


def test_g8():
    pv = {k: gates.PINS[k] for k in ("mvtap_commit", "cotracker_commit")}
    meta = dict(pins=dict(gates.PINS), pins_verified=pv, weights_sha256="x", torch="2", cuda="12", gpu="Tesla T4")
    assert gates.g8(meta)
    assert not gates.g8(dict(meta, pins_verified=dict(pv, cotracker_commit="0")))
    meta["pins"] = dict(meta["pins"], mvtap_commit="0")
    assert not gates.g8(meta)


def test_sha256sums_roundtrip(tmp_path):
    d = tmp_path
    (d / "results_a.json").write_text(json.dumps({"x": 1}))
    (d / "run_meta.json").write_text("{}")
    assert write_sha256sums(str(d)) == 2
    assert check_sha256sums(str(d)) == (True, [])
    (d / "results_a.json").write_text("{}")
    ok, bad = check_sha256sums(str(d))
    assert not ok and bad == ["results_a.json"]


def test_panoptic_selection_listed_ids_exact():
    found = sorted(list(gates.PANOPTIC_IDS) + ["extra1", "extra2", "aaa"])
    sel = gates.select_sequences("panoptic", found)
    assert sel["ok"] and sel["method"] == "listed" and sel["selected"] == sorted(gates.PANOPTIC_IDS)
    assert sel["found"] == found


def test_panoptic_selection_sorted_fallback_and_too_few():
    found = [f"s{i}" for i in range(10)]
    sel = gates.select_sequences("panoptic", found[::-1])
    assert sel["ok"] and sel["method"] == "sorted_fallback" and sel["selected"] == found[:6]
    # five of the six listed ids plus nothing else: fewer than 6 directories -> fail
    assert not gates.select_sequences("panoptic", list(gates.PANOPTIC_IDS[:5]))["ok"]
    # six directories, one listed id missing: fallback to the sorted six (all of them)
    six = list(gates.PANOPTIC_IDS[:5]) + ["other"]
    sel = gates.select_sequences("panoptic", six)
    assert sel["ok"] and sel["method"] == "sorted_fallback" and sel["selected"] == sorted(six)


def test_dexycb_selection_needs_exactly_ten():
    assert gates.select_sequences("dexycb", [f"d{i}" for i in range(10)])["ok"]
    assert not gates.select_sequences("dexycb", [f"d{i}" for i in range(9)])["ok"]
    assert not gates.select_sequences("dexycb", [f"d{i}" for i in range(11)])["ok"]


def test_g1_checks_exact_list():
    name, size, sha = gates.ARCHIVES["panoptic"]
    arch = {"size": size, "sha256": sha}
    sel = gates.select_sequences("panoptic", list(gates.PANOPTIC_IDS) + ["zzz"])
    good = [dict(gates.g1_sequence(make_batch(T=5, N=10)), seq_name=i) for i in sel["selected"]]
    g = gates.g1_dataset(arch, good, "panoptic", sel)
    assert g["ok"] and g["loader_ids"] == sel["selected"] and g["selection"]["method"] == "listed"
    wrong = [dict(x) for x in good]
    wrong[0]["seq_name"] = "zzz"  # loader found a different sequence than the listed one
    assert not gates.g1_dataset(arch, wrong, "panoptic", sel)["ok"]
    assert not gates.g1_dataset(arch, good, "panoptic", dict(sel, ok=False))["ok"]
    assert not gates.g1_dataset(arch, good[:5], "panoptic", sel)["ok"]
