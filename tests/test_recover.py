import random
from fractions import Fraction as Q

from lrf import frontier as F
from lrf import generators as G
from lrf import recover as R


def test_greedy_and_unit_recovery_are_exact_optima():
    rng = random.Random(7)
    for t in range(60):
        inst = G.v2_rational(rng, 1 + t % 10, t)
        fr = F.weighted_frontier(inst)
        for ell in fr.xs() + [fr.lmax / 3]:
            x = R.recover_greedy(inst, ell)
            assert R.max_violation(inst, ell, x) <= 0
            assert R.objective(inst, x) == fr.value(ell)
            if len(set(inst.w)) == 1:
                xu = R.recover_unit(inst, ell)
                assert R.max_violation(inst, ell, xu) <= 0
                assert R.objective(inst, xu) == fr.value(ell)
