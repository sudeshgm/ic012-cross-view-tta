"""Every branch of PREREG section 8."""
import pytest

from ic012.decision import summarize, decide

GATES_OK = {f"G{i}": True for i in range(1, 9)}


def rows(n, a0, b, c, d, oa_d=None, path_d=1.0, spread=(0.0,)):
    """n sequences with per-arm AJ; `spread` adds a per-sequence pattern to D - A0 (zero mean if symmetric)."""
    out = []
    for i in range(n):
        s = spread[i % len(spread)]
        arm = lambda aj, oa=75.0, pl=10.0: dict(AJ=aj, OA=oa, delta_avg=50.0, path_len=pl)
        out.append(dict(arms=dict(A0=arm(a0), B=arm(b), C=arm(c),
                                  D=arm(d + s, oa_d if oa_d is not None else 75.0, 10.0 * path_d))))
    return out


def summ(dex, pan):
    return {"dexycb": summarize(dex), "panoptic": summarize(pan)}


def test_go():
    s = summ(rows(10, 40, 39, 41, 48), rows(6, 40, 39, 41, 47))
    r = decide(s, GATES_OK)
    assert r["decision"] == "GO"


def test_kill_g1_both():
    s = summ(rows(10, 40, 30, 30, 44), rows(6, 40, 30, 30, 43))  # g1 4/3, g2 large
    r = decide(s, GATES_OK)
    assert r["decision"] == "KILL" and "g1_d < 5.0" in r["clause"] and "g2_d" not in r["clause"]


def test_kill_g2_both():
    s = summ(rows(10, 40, 44, 30, 45), rows(6, 40, 30, 45, 46))  # g1 5 / 6, g2 1 / 1
    r = decide(s, GATES_OK)
    assert r["decision"] == "KILL" and "g2_d < 2.0" in r["clause"] and "g1_d" not in r["clause"]


def test_kill_both_clauses():
    s = summ(rows(10, 40, 40, 40, 41), rows(6, 40, 40, 40, 40))
    r = decide(s, GATES_OK)
    assert r["decision"] == "KILL" and "g1_d" in r["clause"] and "g2_d" in r["clause"]


def test_kill_is_not_rescued_by_collapse_guard():
    s = summ(rows(10, 40, 40, 40, 41, oa_d=50, path_d=0.3), rows(6, 40, 40, 40, 41, oa_d=50, path_d=0.3))
    assert decide(s, GATES_OK)["decision"] == "KILL"


def test_mixed_g1_fails_on_one_dataset_only():
    s = summ(rows(10, 40, 39, 41, 48), rows(6, 40, 30, 30, 43))
    r = decide(s, GATES_OK)
    assert r["decision"] == "INCONCLUSIVE" and "mixed: g1_d < 5.0 on panoptic only" in r["clause"]


def test_mixed_g2_fails_on_one_dataset_only():
    s = summ(rows(10, 40, 39, 41, 48), rows(6, 40, 46, 41, 47))
    r = decide(s, GATES_OK)
    assert r["decision"] == "INCONCLUSIVE" and "mixed: g2_d < 2.0 on panoptic only" in r["clause"]


def test_noise_case_large_gain_but_interval_touches_zero():
    s = summ(rows(10, 40, 39, 41, 48), rows(6, 40, 30, 30, 46, spread=(30.0, -30.0, 30.0, -30.0, 30.0, -30.0)))
    assert s["panoptic"]["g1"] >= 5.0 and s["panoptic"]["ci1"][0] <= 0
    r = decide(s, GATES_OK)
    assert r["decision"] == "INCONCLUSIVE" and "noise on panoptic" in r["clause"]


@pytest.mark.parametrize("oa_d,path_d", [(68.0, 1.0), (82.0, 1.0), (75.0, 0.7), (75.0, 1.3)])
def test_collapse_guard(oa_d, path_d):
    s = summ(rows(10, 40, 39, 41, 48), rows(6, 40, 39, 41, 48, oa_d=oa_d, path_d=path_d))
    r = decide(s, GATES_OK)
    assert r["decision"] == "INCONCLUSIVE" and "suspected collapse" in r["clause"]


def test_collapse_guard_edges_pass():
    s = summ(rows(10, 40, 39, 41, 48, oa_d=70.0, path_d=0.8), rows(6, 40, 39, 41, 48, oa_d=80.0, path_d=1.25))
    assert decide(s, GATES_OK)["decision"] == "GO"


@pytest.mark.parametrize("gate", [f"G{i}" for i in range(1, 9)])
def test_invalid_gate_is_inconclusive_never_kill(gate):
    s = summ(rows(10, 40, 40, 40, 41), rows(6, 40, 40, 40, 41))  # would be KILL
    g = dict(GATES_OK)
    g[gate] = False
    r = decide(s, g)
    assert r["decision"] == "INCONCLUSIVE" and "invalid" in r["clause"] and gate in r["clause"]


def test_budget_stop_is_inconclusive():
    s = summ(rows(10, 40, 40, 40, 41), rows(6, 40, 40, 40, 41))  # would be KILL
    g = dict(GATES_OK)
    g["G7"] = False
    r = decide(s, g, complete=False)
    assert r["decision"] == "INCONCLUSIVE" and "incomplete" in r["clause"]


def test_thresholds_exact():
    s = summ(rows(10, 40, 40, 43, 45), rows(6, 40, 40, 43, 45))  # g1 = 5.0, g2 = 2.0, lo1 = 5 > 0
    assert decide(s, GATES_OK)["decision"] == "GO"


def test_best_of_b_and_c_ties_go_to_b():
    s = summarize(rows(10, 40, 41, 41, 48))
    assert s["best"] == "B"
    assert summarize(rows(10, 40, 41, 42, 48))["best"] == "C"
