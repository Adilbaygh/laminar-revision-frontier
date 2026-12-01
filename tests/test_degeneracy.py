from fractions import Fraction as Q

import pytest

from lrf import frontier as F
from lrf import recover as R
from lrf.laminar import LaminarInstance, build_from_family, build_from_nested


def test_single_leaf():
    inst = build_from_nested({"children": [0], "cap": 10}, [4], [3], [5], [2])
    fr = F.weighted_frontier(inst)
    assert fr.lmax == Q(3, 4)
    assert fr.value(0) == 2 * (5 - 3)                    # p > U: forced cut to U
    assert fr.interior_breakpoints == 0


def test_zero_domain_and_zero_demand():
    inst = build_from_nested({"children": [0, 1], "cap": 0}, [2, 0], [2, 1], [1, 1], [1, 1])
    fr = F.weighted_frontier(inst)
    assert fr.lmax == 0 and len(fr.knots) == 1
    assert fr.value(0) == 2
    assert R.objective(inst, R.recover_greedy(inst, 0)) == 2


def test_all_caps_inactive():
    inst = build_from_nested({"children": [0, 1], "cap": None}, [1, 1], [1, 1], [Q(1, 2), Q(1, 4)], [1, 3])
    fr = F.weighted_frontier(inst)
    # only floor events at l = 1/4 (weight 3) and l = 1/2 (weight 1): M = 3 (l - 1/4)_+ + (l - 1/2)_+
    assert fr.knots == ((Q(0), Q(0)), (Q(1, 4), Q(0)), (Q(1, 2), Q(3, 4)), (Q(1), Q(11, 4)))


def test_infeasible_budget_returns_none():
    inst = build_from_nested({"children": [0, 1], "cap": 1}, [1, 1], [1, 1], [1, 1], [1, 1])
    fr = F.weighted_frontier(inst)
    assert fr.inverse(Q(1, 2)) is None and fr.inverse(1) == Q(1, 2)


def test_validation_errors():
    with pytest.raises(ValueError):
        build_from_nested({"children": [0, 1], "cap": 1}, [1, 1], [1, 1], [1, 1], [0, 1])
    with pytest.raises(ValueError):
        build_from_family(3, [({0, 1}, 1), ({1, 2}, 1)], [1] * 3, [1] * 3, [1] * 3, [1] * 3)


def test_family_builder_matches_nested():
    a = build_from_family(4, [({0, 1}, 3), ({2, 3}, 4)], [1] * 4, [1] * 4, [1] * 4, [1, 2, 3, 4], root_cap=5)
    b = build_from_nested({"children": [{"children": [0, 1], "cap": 3}, {"children": [2, 3], "cap": 4}], "cap": 5},
                          [1] * 4, [1] * 4, [1] * 4, [1, 2, 3, 4])
    assert F.weighted_frontier(a).knots == F.weighted_frontier(b).knots
    assert LaminarInstance.from_json(a.to_json()).fingerprint() == a.fingerprint()
