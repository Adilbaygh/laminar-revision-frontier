import random
from fractions import Fraction as Q

from lrf import frontier as F
from lrf import recover as R
from lrf import transform as T


def test_source_equivalent_mapping_is_exact_and_matches_direct_lp():
    rng = random.Random(4)
    for _ in range(25):
        tree = T.lossy_tree_v2(rng)
        inst, g = T.to_source_instance(tree)
        fr = F.weighted_frontier(inst)
        for ell in (Q(0), fr.lmax / 2, fr.lmax):
            x = R.recover_greedy(inst, ell)
            z = T.from_source(x, g)
            assert T.net_max_violation(tree, ell, z) <= 0
            assert T.net_objective(tree, z) == fr.value(ell)
            lp = T.direct_net_lp(tree, ell)
            assert abs(lp["value"] - float(fr.value(ell))) <= 1e-7 * max(1, float(fr.value(ell)))


def test_irrigation_tree_weights_are_inverse_loss_factors():
    rng = random.Random(8)
    tree = T.lossy_tree_irrigation(rng)
    inst, g = T.to_source_instance(tree)
    assert all(inst.w[i] == 1 / g[i] for i in range(inst.n))
    assert all(gi > 1 for gi in g)


def _rank(inst, ell, A):
    """max{x(A): L <= x <= y, laminar caps} by the bottom-up formula of Lemma 2.3(b)."""
    L, y = inst.L(ell), inst.y(ell)
    F_ = []
    for v in inst.nodes:
        s = sum((((y[k] if k in A else L[k]) if kind == "leaf" else F_[k]) for kind, k in v.children), Q(0))
        F_.append(s if v.C is None else min(v.C, s))
    return F_[inst.root] - sum((L[i] for i in range(inst.n) if i not in A), Q(0))


def test_net_metric_selects_lossiest_first_minimal_repair():
    """Theorem 5.2: the net-metric repair is a source-equivalent minimal repair (x(N) = r(N)) and carries the
    least x(S) = r(N) - r(N \\ S) over those repairs on every threshold upper set S = {g >= tau}."""
    rng = random.Random(12)
    for _ in range(20):
        tree = T.lossy_tree_irrigation(rng)
        inst, g = T.to_source_instance(tree)
        allu = frozenset(range(inst.n))
        lm = inst.lmax()
        for ell in (Q(0), lm / 3, lm):
            x = R.recover_greedy(inst, ell)
            rN = _rank(inst, ell, allu)
            assert sum(x) == rN
            for tau in sorted(set(g))[1:]:
                S = frozenset(i for i in range(inst.n) if g[i] >= tau)
                assert sum(x[i] for i in S) == rN - _rank(inst, ell, allu - S)
