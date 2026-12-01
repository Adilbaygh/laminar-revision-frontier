from fractions import Fraction as Q

from lrf import constructions as C
from lrf import frontier as F


def test_example_9_1():
    fr = F.weighted_frontier(C.example_9_1())
    assert fr.knots == C.EXAMPLE_9_1_KNOTS
    assert fr.lmax == Q(2, 5)
    for b, lam in C.EXAMPLE_9_1_INVERSE.items():
        assert fr.inverse(b) == lam


def test_example_9_2():
    fr = F.weighted_frontier(C.example_9_2())
    assert fr.knots == C.EXAMPLE_9_2_KNOTS


def test_chain_counterexample():
    inst = C.chain_counterexample()
    fr = F.weighted_frontier(inst)
    assert (inst.n, inst.m) == (8, 5)
    assert fr.interior_breakpoints == 19 > inst.n + inst.m
    assert tuple(fr.xs()[1:-1]) == C.CHAIN_BREAKPOINTS
    assert fr.lmax == C.CHAIN_LMAX and fr.value(0) == C.CHAIN_M0
