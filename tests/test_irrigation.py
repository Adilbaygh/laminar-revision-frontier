import random

import numpy as np

from lrf import irrigation as IR
from lrf import rh_network as RN


def _season(seed, variant, n=12, m=6):
    rng = random.Random(seed)
    s = IR.season(rng, n, variant, "demand" if seed % 2 else "count", m=m)
    return s, IR.draw_shocks(rng, s)


def test_season_json_roundtrip():
    s, sh = _season(1, "multi")
    s2 = IR.season_from_json(IR.season_to_json(s))
    assert s2 == s
    assert IR.shocks_from_json(IR.shocks_to_json(sh)) == sh


def test_laminar_view_matches_lp_values():
    for seed in (1, 3, 5):
        s, sh = _season(seed, "single")
        (x0, z0), _ = RN.initial_plan(s, "PL")
        data = IR.apply_shocks(s, sh)                      # a forecast that differs from the plan's data
        F = IR.float_view(data)
        lam_ref = RN.plan_floor(x0, F)
        k = 2
        M = RN.NetModel(F, k, x0[:k], z0[:k], x0[k:], RN.Counter(), p_z=z0[k:])
        from fractions import Fraction as Q
        co = IR.coefficients(s)
        src = sum((Q(float(z0[j, l])) * co["beta"][l] for j in range(k) for l in range(z0.shape[1])), Q(0))
        budget = 0.1 * float(x0.sum())
        ev = RN.exact_frontier_values(data, k, src, x0[k:], budget, lam_ref, F["scale"])
        lp = RN.lp_frontier_values(M, budget, lam_ref, target_override=ev["target"])
        assert abs(lp["bmin"] - ev["bmin"]) <= 1e-7 * max(1, abs(ev["bmin"]))
        assert abs(lp["cap"] - ev["cap"]) <= 1e-7
        assert abs(lp["B"] - ev["B"]) <= 1e-7 * max(1, abs(ev["B"]))


def test_dual_leximin_agrees_with_individual_tests():
    for seed, variant in ((2, "multi"), (4, "single"), (6, "multi")):
        s, _ = _season(seed, variant, n=16, m=8)
        F = IR.float_view(s)
        M = RN.NetModel(F, 0, np.zeros((0, F["n"])), np.zeros((0, F["L"])), None, RN.Counter())
        a = RN.leximin(M)
        b = RN.leximin(M, check=True)                      # raises if a dual-blocked period is free
        assert np.allclose(a, b, atol=1e-9)


def test_policies_feasible_oracle_dominates_and_no_leakage():
    s, sh = _season(7, "multi", n=10, m=6)
    (x0, z0), _ = RN.initial_plan(s, "PL")
    lam = RN.plan_floor(x0, IR.float_view(s))
    oracle = RN.oracle(s, sh)["floor"]
    for pol in RN.POLICIES:
        out = RN.run_policy(s, sh, pol, (x0, z0), lam)
        assert out["max_true_violation"] <= 1e-6
        assert oracle >= out["floor"] - 1e-6
    alt = IR.redraw_hidden(random.Random(1), sh, s)
    for pol in ("B1", "B2", "RH-LR"):
        assert RN.leakage_check(s, sh, alt, pol, (x0, z0), lam) <= 1e-9


def test_no_revision_without_shocks_for_pl_and_rhlr():
    s, _ = _season(9, "single", n=12, m=6)
    (x0, z0), _ = RN.initial_plan(s, "PL")
    lam = RN.plan_floor(x0, IR.float_view(s))
    for pol in ("B1", "RH-LR"):
        out = RN.run_policy(s, [], pol, (x0, z0), lam, exact=(pol == "RH-LR"))
        assert out["total_revision_rel"] <= 1e-6
