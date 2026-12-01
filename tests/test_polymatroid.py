import random

from lrf import polymatroid as P


def test_network_formula_matches_direct_lp():
    rng = random.Random(33)
    count = 0
    for _ in range(15):
        net = P.network_instance(rng)
        for ell in P.rational_targets(net, rng):
            val, Hs = P.formula_value(net, ell)
            lpv = P.direct_lp(net, ell)
            assert abs(lpv - float(val)) <= 1e-7 * max(1, abs(float(val)))
            assert all(b >= a for a, b in zip(Hs[:-1], Hs[1:]))
            count += 1
    assert count >= 15
