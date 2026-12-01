import math
import random
from fractions import Fraction as Q

from lrf import constructions as C
from lrf import frontier as F
from lrf import generators as G


def test_random_shapes_respect_all_bounds():
    rng = random.Random(21)
    for shape in ("random", "binary", "star", "chain"):
        for n in (4, 8, 12):
            for r in (1, 3, None):
                inst = G.shaped(rng, shape, n, r)
                fr = F.weighted_frontier(inst)
                b = F.breakpoint_bounds(inst)
                K = fr.interior_breakpoints
                assert K <= b["bound_n_plus_sum_rv"] <= b["bound_n_plus_rm"]
                assert K <= b["bound_review_log_floor"]


def test_star_family_attains_2n_minus_2():
    for n in (4, 6, 10):
        assert F.weighted_frontier(C.star_family(n)).interior_breakpoints == 2 * n - 2


def test_balanced_family_small():
    raw = C.balanced_start()
    expected = {2: (1, 1), 4: (5, 4), 8: (14, 12), 16: (35, 32)}
    while True:
        inst = C.balanced_instance(raw)
        fr = F.weighted_frontier(inst)
        prot = sum(1 for x in fr.xs()[1:-1] if x <= Q(1, 2))
        assert (fr.interior_breakpoints, prot) == expected[inst.n]
        assert prot >= inst.n * int(math.log2(inst.n)) // 2
        if inst.n == 16:
            break
        raw, _ = C.balanced_double(raw)


def test_r_copies_small():
    raw = C.balanced_start()
    raws = {2: raw}
    for _ in range(2):
        raw, _ = C.balanced_double(raw)
        raws[len(raw["d"])] = raw
    inst = C.r_copies_family(raws[4], 4)                # n = 16, r = 4
    fr = F.weighted_frontier(inst)
    prot = sum(1 for x in fr.xs()[1:-1] if x <= Q(1, 2))
    assert len(set(inst.w)) == 4 and inst.n == 16
    assert prot >= 16 * 2 // 2
    assert fr.interior_breakpoints <= 16 * (2 + 2)


def test_r_copies_many_copies():
    """Past 32 copies the earlier scale rule pushed the common domain endpoint below 1/2 (q = 4, 64
    copies gave 215 < 256 protected knots); the bounded scales keep every claim of Lemma 4.1."""
    raw = C.balanced_start()
    for _ in range(1):
        raw, _ = C.balanced_double(raw)                 # q = 4
    base_knots = F.weighted_frontier(C.balanced_instance(raw)).xs()[1:-1]
    for copies in (64, 128):
        inst = C.r_copies_family(raw, copies)
        fr = F.weighted_frontier(inst)
        scales = [Q(v) for v in inst.meta["scales"]]
        assert scales[0] == 1 and all(a < b for a, b in zip(scales, scales[1:])) and scales[-1] < Q(5, 4)
        scaled = [{x / s for x in base_knots} for s in scales]
        union = set().union(*scaled)
        assert len(union) == sum(len(v) for v in scaled)            # pairwise disjoint
        assert fr.lmax > Q(1, 2)
        knots = fr.xs()[1:-1]
        assert set(knots) == {x for x in union if x < fr.lmax}      # M = sum of the scaled copies
        n = inst.n
        prot = sum(1 for x in knots if x <= Q(1, 2))
        assert len(set(inst.w)) == 4 and prot == n * 2 // 2
        assert fr.interior_breakpoints <= n * (2 + 2)
