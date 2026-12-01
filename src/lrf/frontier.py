"""Exact revision frontier M_w(l) (Theorems 3.1 and 3.2, Section 3.3) and its certificates.

* unit case: (3.1) and the antichain certificate (3.2) (Theorem 3.1);
* weighted case: (2.8) and (3.3) (Theorem 3.2), computed as one exact PWL function on [0, lmax];
* breakpoint bounds: n + r m and the resource-specific n + sum_v r_v (Theorem 4.1),
  and the depth-independent bound m + n(5 log2 n + 4) (Theorem 4.2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations

from . import pwl
from .laminar import LaminarInstance
from .pwl import as_q

Q = Fraction


# ---------------------------------------------------------------------- leaf curves
def leaf_curves(inst: LaminarInstance, lm):
    """L_i(l) = l d_i and y_i(l) of (2.4) as exact PWL functions on [0, lm]."""
    L, Y = [], []
    for i in range(inst.n):
        di = inst.d[i]
        L.append(pwl.affine(0, di, lm))
        a = min(inst.p[i], inst.U[i])
        if lm == 0 or di == 0 or a / di >= lm:
            Y.append(pwl.constant(a, lm))          # projection never reaches the floor
        elif a == 0:
            Y.append(L[i])                         # y = floor everywhere
        else:
            Y.append(((Q(0), a), (a / di, a), (lm, lm * di)))
    return L, Y


def base_term(inst, Y, L):
    """sum_i w_i (|y_i - p_i| + s_i) of (3.3), with s_i = y_i - L_i (both PWL)."""
    parts = []
    for i in range(inst.n):
        if inst.p[i] <= inst.U[i]:
            # y >= p on the domain, so |y - p| + y - L = 2y - p - L
            f = pwl.add_many([pwl.scale(Y[i], 2), pwl.scale(L[i], -1)])
            f = pwl.shift(f, -inst.p[i])
        else:
            # y = U < p, so |y - p| + y - L = p - L
            f = pwl.shift(pwl.scale(L[i], -1), inst.p[i])
        parts.append(pwl.scale(f, inst.w[i]))
    return pwl.add_many(parts)


@dataclass
class Frontier:
    knots: tuple
    lmax: Fraction
    stats: dict = field(default_factory=dict)

    @property
    def interior_breakpoints(self):
        return pwl.interior_knots(self.knots)

    def value(self, ell):
        return pwl.evaluate(self.knots, ell)

    def inverse(self, budget):
        """Lambda(B) of (2.2) and (3.4); None if B < M(0)."""
        return pwl.inverse_right(self.knots, budget)

    def slopes(self):
        return pwl.slopes(self.knots)

    def xs(self):
        return [x for x, _ in self.knots]


def weighted_frontier(inst: LaminarInstance) -> Frontier:
    """M_w on [0, lmax] by (3.3), with incremental recomputation between weight prefixes.

    Moving from S_{j-1} to S_j only the ancestors of the newly added leaves are
    recomputed, so the number of node recomputations equals sum_v r_v.
    """
    lm = inst.lmax()
    L, Y = leaf_curves(inst, lm)
    base = base_term(inst, Y, L)
    anc = inst.ancestors()
    # F^{empty}_v = L_v because L is feasible on [0, lmax] (Lemma 2.1)
    F = [pwl.affine(0, sum((inst.d[i] for i in v.idx), Q(0)), lm) for v in inst.nodes]
    in_S = [False] * inst.n
    levels = inst.distinct_weights() + [Q(0)]
    Lroot = pwl.affine(0, sum(inst.d, Q(0)), lm)
    terms = [base]
    recomputations, max_size = 0, 0
    by_weight = {}
    for i in range(inst.n):
        by_weight.setdefault(inst.w[i], []).append(i)
    for j in range(len(levels) - 1):
        dirty = set()
        for i in by_weight[levels[j]]:
            in_S[i] = True
            dirty.update(anc[i])
        for vid in sorted(dirty):                      # postorder ids: children first
            v = inst.nodes[vid]
            parts = [(Y[c] if in_S[c] else L[c]) if kind == "leaf" else F[c] for kind, c in v.children]
            F[vid] = pwl.clip_upper(pwl.add_many(parts), v.C)   # Lemma 2.3(b)
            recomputations += 1
            max_size = max(max_size, len(F[vid]))
        H = pwl.add_many([F[inst.root], pwl.scale(Lroot, -1)])  # (2.8)
        terms.append(pwl.scale(H, -(levels[j] - levels[j + 1])))  # (3.3)
    M = pwl.add_many(terms)
    return Frontier(M, lm, dict(levels=len(levels) - 1, node_recomputations=recomputations,
                                max_node_curve=max_size))


def unit_frontier(inst: LaminarInstance) -> Frontier:
    """Equal-weight frontier by (3.1) directly; requires all weights equal."""
    if len(set(inst.w)) != 1:
        raise ValueError("unit_frontier requires equal weights")
    c = inst.w[0]
    lm = inst.lmax()
    L, Y = leaf_curves(inst, lm)
    F = []
    for v in inst.nodes:
        parts = [Y[k] if kind == "leaf" else F[k] for kind, k in v.children]
        F.append(pwl.clip_upper(pwl.add_many(parts), v.C))
    dev = []
    for i in range(inst.n):
        if inst.p[i] <= inst.U[i]:
            dev.append(pwl.shift(Y[i], -inst.p[i]))
        else:
            dev.append(pwl.constant(inst.p[i] - inst.U[i], lm))
    M = pwl.add_many(dev + Y + [pwl.scale(F[-1], -1)])          # (3.1)
    return Frontier(pwl.scale(M, c), lm, {})


# ---------------------------------------------------------------------- pointwise formulas
def _F_root(inst, values_leaf):
    F = []
    for v in inst.nodes:
        s = sum((values_leaf[k] if kind == "leaf" else F[k] for kind, k in v.children), Q(0))
        F.append(s if v.C is None else min(v.C, s))
    return F


def point_value_unit(inst: LaminarInstance, ell):
    """(3.1) at one point, weights assumed equal to w[0]."""
    ell = as_q(ell)
    y = inst.y(ell)
    F = _F_root(inst, y)
    return inst.w[0] * (sum(abs(y[i] - inst.p[i]) for i in range(inst.n)) + sum(y) - F[-1])


def point_value(inst: LaminarInstance, ell):
    """(3.3) at one point by scalar recursion over all weight prefixes."""
    ell = as_q(ell)
    y, L = inst.y(ell), inst.L(ell)
    total = sum(inst.w[i] * (abs(y[i] - inst.p[i]) + y[i] - L[i]) for i in range(inst.n))
    levels = inst.distinct_weights() + [Q(0)]
    Lroot = sum(L, Q(0))
    for j in range(len(levels) - 1):
        vals = [y[i] if inst.w[i] >= levels[j] else L[i] for i in range(inst.n)]
        total -= (levels[j] - levels[j + 1]) * (_F_root(inst, vals)[-1] - Lroot)
    return total


# ---------------------------------------------------------------------- antichain certificate
def antichain_certificate(inst: LaminarInstance, ell):
    """(3.2), first form: E_v = max(0, sum_w E_w, Y_v - C_v); returns (E_root, maximizing antichain)."""
    y = inst.y(as_q(ell))
    E, J = [], []
    for v in inst.nodes:
        sub = sum((E[k] for kind, k in v.children if kind == "node"), Q(0))
        subJ = set().union(*[J[k] for kind, k in v.children if kind == "node"]) if v.children else set()
        own = None if v.C is None else sum(y[i] for i in v.idx) - v.C
        best, bestJ = Q(0), set()
        if sub > best:
            best, bestJ = sub, subJ
        if own is not None and own > best:
            best, bestJ = own, {len(E)}
        E.append(best)
        J.append(bestJ)
    return E[-1], J[-1]


def antichain_bruteforce(inst: LaminarInstance, ell, max_nodes=12):
    """(3.2), second form, by enumeration of all antichains of capacitated nodes (small trees only)."""
    y = inst.y(as_q(ell))
    cand = [j for j, v in enumerate(inst.nodes) if v.C is not None]
    if len(cand) > max_nodes:
        raise ValueError("tree too large for brute force")
    excess = {j: sum(y[i] for i in inst.nodes[j].idx) - inst.nodes[j].C for j in cand}
    best = Q(0)
    for k in range(1, len(cand) + 1):
        for J in combinations(cand, k):
            sets = [inst.nodes[j].idx for j in J]
            if all(not (a & b) for a, b in combinations(sets, 2)):
                best = max(best, sum(excess[j] for j in J))
    return best


# ---------------------------------------------------------------------- bounds
def breakpoint_bounds(inst: LaminarInstance):
    """Upper bounds on the number of interior breakpoints."""
    n, m = inst.n, inst.m
    r = len(set(inst.w))
    rv = inst.r_per_node()
    log_bound = m + n * (5 * math.log2(n) + 4) if n >= 1 else 0
    return {
        "n": n, "m": m, "r": r, "sum_rv": sum(rv),
        "bound_n_plus_rm": n + r * m,                 # Theorem 4.1, coarse form
        "bound_n_plus_sum_rv": n + sum(rv),           # Theorem 4.1
        "bound_review_log_floor": math.floor(log_bound),  # Theorem 4.2 (historical key name)
    }
