import random

from lrf import frontier as F
from lrf import generators as G
from lrf import lp_reference as LP


def test_lp_dual_budget_and_domain_agree_with_exact():
    rng = random.Random(9)
    for t in range(30):
        inst = G.v2_rational(rng, 2 + t % 9, t)
        fr = F.weighted_frontier(inst)
        assert abs(LP.lmax_lp(inst) - float(fr.lmax)) <= 1e-9
        for ell in fr.xs()[:3]:
            v = float(fr.value(ell))
            assert abs(LP.solve_repair(inst, ell)["value"] - v) <= 1e-7 * max(1, abs(v))
            assert abs(LP.solve_dual(inst, ell)["value"] - v) <= 1e-7 * max(1, abs(v))
        M0, Mend = fr.value(0), fr.value(fr.lmax)
        for B in (M0, (M0 + Mend) / 2):
            assert abs(LP.solve_budget(inst, B)["value"] - float(fr.inverse(B))) <= 1e-7
