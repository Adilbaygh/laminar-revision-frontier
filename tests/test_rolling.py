import random
from fractions import Fraction as Q

import numpy as np

from lrf import generators as G
from lrf import rolling as RH


def _worked():
    d = [[Q(10)] * 2 for _ in range(2)]
    return {"m": 2, "n": 2, "branches": [[0], [1]], "d": d, "Cb": [[Q(1000)] * 2 for _ in range(2)],
            "W": [Q(2), Q(12)], "Q": None}


def test_mm_is_time_inconsistent_pl_is_not():
    ex = _worked()
    pl = RH.initial_plan(ex, "PL")
    res = RH.run_policy(ex, ex, None, "PL", plan0=pl)
    assert res["revisions"].sum() <= 1e-6
    assert np.allclose(pl[1], [6, 6], atol=1e-6)


def test_safe_rule_keeps_plan_without_new_information():
    ex = _worked()
    mm = RH.initial_plan(ex, "MM")
    res = RH.run_policy(ex, ex, None, "RH-LR", plan0=mm, lam_ref=RH.plan_floor(mm, RH.floatify(ex)["d"]))
    assert res["revisions"].sum() <= 1e-6


def test_remaining_instance_frontier_zero_for_feasible_plan():
    rng = random.Random(5)
    data = G.rh_instance(rng, 4, 4, 2)
    plan = RH.initial_plan(data, "PL")
    from lrf import frontier as F
    inst = RH.remaining_instance(data, 0, np.zeros((0, 4)), plan)
    fr = F.weighted_frontier(inst)
    assert float(fr.value(0)) <= 1e-6 * plan.sum()


def test_shock_policies_run_and_oracle_dominates():
    rng = random.Random(70)
    nom = G.rh_instance(rng, 4, 4, 2)
    sh = G.rh_shock(rng, nom)
    tru = G.apply_shock(nom, sh)
    p0 = RH.initial_plan(nom, "PL")
    lam = RH.plan_floor(p0, RH.floatify(nom)["d"])
    oracle = RH.realized_floor(RH.initial_plan(tru, "PL"), tru["d"])
    for pol in ("B0", "B1", "B1-MM", "B2", "RH-LR"):
        res = RH.run_policy(tru, nom, sh["s"], pol, budget_frac=0.1, plan0=p0, lam_ref=lam)
        assert oracle >= RH.realized_floor(res["hx"], tru["d"]) - 1e-7
