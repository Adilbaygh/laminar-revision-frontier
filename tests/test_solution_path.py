import random

from lrf import frontier as F
from lrf import generators as G
from lrf import recover as R


def test_interpolated_plans_are_exactly_optimal():
    rng = random.Random(2)
    total = 0
    for t in range(40):
        inst = G.v2_rational(rng, 2 + t % 10, 2 * t)          # even iterations: positive domains
        fr = F.weighted_frontier(inst)
        checks, fails = R.path_checks(inst, fr, rng)
        assert fails == 0
        total += checks
    assert total > 100
