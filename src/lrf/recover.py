"""Exact primal recovery of an optimal revised plan, feasibility checks, and the solution path."""
from __future__ import annotations

import random
from fractions import Fraction

from .laminar import LaminarInstance
from .pwl import as_q

Q = Fraction


def objective(inst: LaminarInstance, x):
    """Weighted L1 revision sum_i w_i |x_i - p_i| of (2.2)."""
    return sum(inst.w[i] * abs(x[i] - inst.p[i]) for i in range(inst.n))


def max_violation(inst: LaminarInstance, ell, x):
    """Largest violation of (2.1) (exact); 0 means feasible."""
    ell = as_q(ell)
    worst = Q(0)
    for i in range(inst.n):
        worst = max(worst, ell * inst.d[i] - x[i], x[i] - inst.U[i])
    for v in inst.nodes:
        if v.C is not None:
            worst = max(worst, sum(x[i] for i in v.idx) - v.C)
    return worst


def recover_greedy(inst: LaminarInstance, ell):
    """Weighted recovery: polymatroid greedy in descending weight on delta = x - L, delta <= s = y - L.

    Optimal for every weight vector (Edmonds); see Lemma 2.3(a) and Section 3.3 of the article.
    """
    ell = as_q(ell)
    L, y = inst.L(ell), inst.y(ell)
    anc = inst.ancestors()
    load = [sum((L[i] for i in v.idx), Q(0)) for v in inst.nodes]
    x = list(L)
    for i in sorted(range(inst.n), key=lambda k: (-inst.w[k], k)):
        room = y[i] - L[i]
        for vid in anc[i]:
            C = inst.nodes[vid].C
            if C is not None:
                room = min(room, C - load[vid])
        if room > 0:
            x[i] += room
            for vid in anc[i]:
                load[vid] += room
    return tuple(x)


def recover_unit(inst: LaminarInstance, ell):
    """Equal-weight recovery in O(N): bottom-up F_v of Theorem 3.1, then top-down distribution."""
    ell = as_q(ell)
    L, y = inst.L(ell), inst.y(ell)
    F, Lsub = [], []
    for v in inst.nodes:
        s = sum((y[k] if kind == "leaf" else F[k] for kind, k in v.children), Q(0))
        F.append(s if v.C is None else min(v.C, s))
        Lsub.append(sum((L[i] for i in v.idx), Q(0)))
    x = [None] * inst.n
    target = {inst.root: F[inst.root]}
    for vid in range(inst.m - 1, -1, -1):              # parents before children
        v = inst.nodes[vid]
        kids = [(kind, k, y[k] if kind == "leaf" else F[k], L[k] if kind == "leaf" else Lsub[k])
                for kind, k in v.children]
        excess = sum(hi for _, _, hi, _ in kids) - target[vid]
        for kind, k, hi, lo in kids:
            give = hi
            if excess > 0:
                cut = min(excess, hi - lo)
                give -= cut
                excess -= cut
            if kind == "leaf":
                x[k] = give
            else:
                target[k] = give
        if excess != 0:
            raise AssertionError("top-down distribution failed (target below the floors)")
    return tuple(x)


def interpolate(xa, xb, theta):
    theta = as_q(theta)
    return tuple((1 - theta) * a + theta * b for a, b in zip(xa, xb))


def path_checks(inst: LaminarInstance, frontier, rng: random.Random, thetas=(Q(1, 4), Q(1, 2), Q(3, 4))):
    """Proposition 3.1: the interpolation of optimal plans at consecutive knots is exactly optimal.

    Returns (number of checks, number of failures).
    """
    xs = frontier.xs()
    if len(xs) < 2:
        return 0, 0
    sols = [recover_greedy(inst, l) for l in xs]
    checks = fails = 0
    for (la, lb), xa, xb in zip(zip(xs[:-1], xs[1:]), sols[:-1], sols[1:]):
        extra = Q(rng.randint(1, 999), 1000)
        for th in tuple(thetas) + (extra,):
            ell = (1 - th) * la + th * lb
            x = interpolate(xa, xb, th)
            checks += 1
            if max_violation(inst, ell, x) > 0 or objective(inst, x) != frontier.value(ell):
                fails += 1
    return checks, fails
