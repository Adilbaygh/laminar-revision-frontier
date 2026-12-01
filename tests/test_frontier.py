import random
from fractions import Fraction as Q

from lrf import frontier as F
from lrf import generators as G
from lrf import pwl


def _instances(k=60, seed=11):
    rng = random.Random(seed)
    return [G.v2_rational(rng, 1 + t % 12, t) for t in range(k)]


def test_pwl_equals_pointwise_formula_17():
    rng = random.Random(1)
    for inst in _instances():
        fr = F.weighted_frontier(inst)
        assert pwl.is_convex(fr.knots) and pwl.is_nondecreasing(fr.knots)
        xs = fr.xs()
        pts = xs + [(a + b) / 2 for a, b in zip(xs[:-1], xs[1:])] + [fr.lmax * Q(rng.randint(0, 99), 99)]
        for ell in pts:
            assert fr.value(ell) == F.point_value(inst, ell)


def test_unit_formula_12_matches_17():
    for inst in _instances():
        if len(set(inst.w)) != 1:
            continue
        fr = F.weighted_frontier(inst)
        assert F.unit_frontier(inst).knots == fr.knots
        for ell in fr.xs():
            assert F.point_value_unit(inst, ell) == fr.value(ell)


def test_antichain_13_14():
    for inst in _instances(40, seed=5):
        fr = F.weighted_frontier(inst)
        for ell in fr.xs():
            y = inst.y(ell)
            E, J = F.antichain_certificate(inst, ell)
            assert E == sum(y) - F._F_root(inst, y)[-1]
            assert E == F.antichain_bruteforce(inst, ell)
            # the returned antichain attains the value
            assert E == sum((sum(y[i] for i in inst.nodes[j].idx) - inst.nodes[j].C for j in J), Q(0))


def test_recomputations_equal_sum_rv():
    for inst in _instances(30, seed=3):
        fr = F.weighted_frontier(inst)
        assert fr.stats["node_recomputations"] == sum(inst.r_per_node())
