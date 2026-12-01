"""Arbitrary numbers r of distinct weights (experiment e10): weight-shift identity, shifted copies,
perfect-binary bound on sum_v r_v."""
import random
from fractions import Fraction as Q

from lrf import constructions as C
from lrf import frontier as F
from lrf import generators as G
from lrf.laminar import LaminarInstance


def _shift(inst, c):
    return LaminarInstance(inst.d, inst.U, inst.p, [v + c for v in inst.w], inst.nodes)


def _unit(inst):
    return LaminarInstance(inst.d, inst.U, inst.p, [1] * inst.n, inst.nodes)


def test_weight_shift_identity_random():
    rng = random.Random(31)
    for t in range(40):
        inst = G.v2_rational(rng, 2 + t % 9, t)
        c = (Q(1), Q(3, 2), Q(6))[t % 3]
        fw, fc, f1 = F.weighted_frontier(inst), F.weighted_frontier(_shift(inst, c)), F.unit_frontier(_unit(inst))
        assert fw.lmax == fc.lmax == f1.lmax
        for x in sorted(set(fw.xs()) | set(fc.xs()) | set(f1.xs())):
            assert fc.value(x) == fw.value(x) + c * f1.value(x)
        assert set(fc.xs()[1:-1]) == set(fw.xs()[1:-1]) | set(f1.xs()[1:-1])


def test_weight_shift_identity_binding_shapes():
    rng = random.Random(32)
    for shape in ("random", "binary", "chain"):
        for r in (1, 3, None):
            inst = G.shaped(rng, shape, 8, r)
            fw, fc, f1 = F.weighted_frontier(inst), F.weighted_frontier(_shift(inst, Q(2))), F.unit_frontier(_unit(inst))
            for x in sorted(set(fw.xs()) | set(fc.xs()) | set(f1.xs())):
                assert fc.value(x) == fw.value(x) + 2 * f1.value(x)


def _raws(max_q):
    raw = C.balanced_start()
    out = {2: raw}
    while len(raw["d"]) < max_q:
        raw, _ = C.balanced_double(raw)
        out[len(raw["d"])] = raw
    return out


def test_general_r_family_n16():
    raws = _raws(8)
    n = 16
    for r in (3, 5, 6, 7, 12, 13, 15):
        t = r.bit_length() - 1
        q = 1 << t
        inst = C.general_r_family(raws[q], n // q, r - q)
        plain = C.r_copies_family(raws[q], n // q)
        fg, fu = F.weighted_frontier(inst), F.weighted_frontier(plain)
        assert len(set(inst.w)) == r and inst.n == n
        assert fg.xs() == fu.xs()                       # the shift keeps every knot
        assert len({fg.value(x) - fu.value(x) for x in fg.xs()}) == 1
        prot = sum(1 for x in fg.xs()[1:-1] if x <= Q(1, 2))
        assert prot >= (n // 2) * t
        assert fg.lmax > Q(1, 2)
        b = F.breakpoint_bounds(inst)
        assert fg.interior_breakpoints <= b["bound_n_plus_sum_rv"] <= n + C.perfect_binary_sum_rv_bound(n, r)


def test_perfect_binary_bound_closed_form():
    for h in range(1, 11):
        n = 1 << h
        for r in range(1, n + 1):
            t = r.bit_length() - 1
            assert C.perfect_binary_sum_rv_bound(n, r) == n * t + n * r // (1 << t) - r
            assert n + C.perfect_binary_sum_rv_bound(n, r) < n * (t + 3)
