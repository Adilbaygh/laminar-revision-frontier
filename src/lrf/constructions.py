"""Worked examples and extremal families.

* example_9_1, example_9_2: Example 3.1 (a) and (b) of the article;
* chain_counterexample: the 8-leaf chain with 19 > n + m = 13 breakpoints (Example 4.1);
* star_family: one resource, 2n - 2 breakpoints;
* balanced_family: the doubling construction of Theorem 4.3 (Appendix B), with an
  exact rational choice of delta and epsilon that satisfies the conditions of
  Appendix B; the counts are 1, 5, 14, 35, 86, 205, 477 for n = 2, ..., 128;
* r_copies_family: n/q copies of the q-leaf balanced instance reusing the same q
  weights (r = q) under a non-binding perfect binary tree; copy c has its demands scaled
  by s_c in [1, 1 + SCALE_SPAN) so that the knot sets of the copies are pairwise disjoint
  and all protected knots stay inside the common domain (Lemma 4.1, see
  r_copies_family);
* general_r_family: the same copies with the weights of the last copy increased by k, which
  gives r = q + k distinct weights for an r that is not a power of two (extension of
  Proposition 4.1, experiment e10).
"""
from __future__ import annotations

from fractions import Fraction

from . import pwl
from .laminar import LaminarInstance, Node, build_from_nested

Q = Fraction
FORMAL_END = Q(9, 10)


# ---------------------------------------------------------------------- Example 3.1 (a), (b)
def example_9_1():
    """Two periods x two users, d = U = 10, p = (8, 2, 8, 2), period caps 10, season cap 16."""
    tree = {"children": [{"children": [0, 1], "cap": 10}, {"children": [2, 3], "cap": 10}], "cap": 16}
    d = [10] * 4
    return build_from_nested(tree, d, d, [8, 2, 8, 2], [1] * 4, name="example_9_1")


EXAMPLE_9_1_KNOTS = ((Q(0), Q(4)), (Q(1, 5), Q(4)), (Q(2, 5), Q(12)))
EXAMPLE_9_1_INVERSE = {Q(4): Q(1, 5), Q(6): Q(1, 4), Q(8): Q(3, 10), Q(12): Q(2, 5)}


def example_9_2():
    """d = U = 1, p = (1, 3/5, 1/5), w = (1, 2, 4), one resource C = 3/2."""
    tree = {"children": [0, 1, 2], "cap": Q(3, 2)}
    return build_from_nested(tree, [1] * 3, [1] * 3, [1, Q(3, 5), Q(1, 5)], [1, 2, 4], name="example_9_2")


EXAMPLE_9_2_KNOTS = ((Q(0), Q(3, 10)), (Q(1, 5), Q(3, 10)), (Q(9, 20), Q(31, 20)), (Q(1, 2), Q(19, 10)))


# ---------------------------------------------------------------------- chain certificate
CHAIN_D = (221, 460, 1157, 42, 229, 582, 1281, 112)
CHAIN_P = (33, 187, 194, 7, 159, 95, 235, 14)
CHAIN_W = (5, 8, 1, 3, 7, 2, 6, 4)
CHAIN_PREFIXES = ((2, 214), (4, 384), (5, 467), (7, 750), (8, 760))
CHAIN_BREAKPOINTS = tuple(Q(s) for s in (
    "36/1157", "87/1157", "22/291", "138/1781", "94/1199", "8/97", "13/154", "121/1420", "5/56",
    "27/221", "1/8", "170/1199", "293/1975", "33/221", "95/582", "1/6", "194/1157", "94/551",
    "235/1281"))
CHAIN_LMAX = Q(190, 1021)
CHAIN_M0 = Q(188)


def chain_counterexample():
    """Nested prefix resources over 8 leaves (U = d); 19 interior breakpoints > n + m = 13."""
    tree = None
    start = 0
    for size, cap in CHAIN_PREFIXES:
        kids = ([tree] if tree is not None else []) + list(range(start, size))
        tree = {"children": kids, "cap": cap}
        start = size
    return build_from_nested(tree, CHAIN_D, CHAIN_D, CHAIN_P, CHAIN_W, name="chain_counterexample")


# ---------------------------------------------------------------------- star family
def star_family(n):
    """One resource; leaf 0 is an expensive reservoir, leaves 1..n-1 are cheap with increasing weights.

    The cheap leaves are cut to their floors one by one and later pin one by one:
    (n - 1) + (n - 1) = 2n - 2 interior breakpoints against the bound n + r m = 2n.
    """
    if n < 2:
        raise ValueError("n >= 2")
    spread = Q(1, 10 * n * n)
    d = [Q(100)] + [Q(1)] * (n - 1)
    p = [Q(95)] + [Q(3, 10) + j * spread for j in range(1, n)]
    w = [Q(1000)] + [Q(j) for j in range(1, n)]
    C = sum(p) - Q(1, 5)
    tree = {"children": list(range(n)), "cap": C}
    return build_from_nested(tree, d, d, p, w, name=f"star_{n}")


# ---------------------------------------------------------------------- balanced doubling family
def _leaf_curve(selected, d):
    if selected:
        return ((Q(0), Q(1)), (FORMAL_END, Q(1)))
    return ((Q(0), Q(0)), (FORMAL_END, FORMAL_END * d))


def _root_curves(inst):
    d, order, tree = inst["d"], inst["order"], inst["tree"]
    out = []
    for j in range(len(d) + 1):
        selected = set(order[:j])

        def visit(node):
            if isinstance(node, int):
                return _leaf_curve(node in selected, d[node])
            return pwl.clip_upper(pwl.add_many([visit(c) for c in node["children"]]), node["cap"])

        out.append(visit(tree))
    return out


def _clipping_times(curves, cap):
    return [next(x for x, y in c if y == cap) for c in curves]


def _knot_union(curves):
    return {x for c in curves[1:-1] for x, _ in c[1:-1]}


def _shift(node, offset):
    if isinstance(node, int):
        return node + offset
    return {"children": [_shift(c, offset) for c in node["children"]], "cap": node["cap"]}


def _endpoint(inst):
    def visit(node):
        if isinstance(node, int):
            return inst["d"][node], Q(1) / inst["d"][node]
        vals = [visit(c) for c in node["children"]]
        dem = sum(v for v, _ in vals)
        return dem, min([node["cap"] / dem] + [e for _, e in vals])
    return visit(inst["tree"])[1]


def balanced_start():
    return {"d": [Q(1), Q(1)], "order": [0, 1], "tree": {"children": [0, 1], "cap": Q(3, 2)}}


def balanced_double(old):
    """One doubling step of the construction of Theorem 4.3 (delta and epsilon as in Appendix B)."""
    q = len(old["d"])
    cap = old["tree"]["cap"]
    curves = _root_curves(old)
    times = _clipping_times(curves, cap)
    old_knots = _knot_union(curves)
    delta = Q(1, 50 * q)
    while (any(times[j] / (1 + delta) <= times[j + 1] for j in range(q - 1))
           or old_knots.intersection(x / (1 + delta) for x in old_knots)):
        delta /= 2
    right = _shift(old["tree"], q)
    order = [x for pair in zip(old["order"], [i + q for i in old["order"]]) for x in pair]
    demands = old["d"] + [v * (1 + delta) for v in old["d"]]
    gaps = []
    for j in range(2 * q):
        lc, rc = (j + 1) // 2, j // 2
        earlier = min(times[lc], times[rc] / (1 + delta))
        total = pwl.evaluate(curves[lc], earlier) + pwl.evaluate(curves[rc], earlier * (1 + delta))
        gaps.append(2 * cap - total)
    if min(gaps) <= 0:
        raise AssertionError("gap condition failed")
    eps = min(min(gaps) / 4, cap * delta / (2 * (1 + delta)))
    inherited = old_knots | {x / (1 + delta) for x in old_knots}
    while True:
        new = {"d": demands, "order": order, "tree": {"children": [old["tree"], right], "cap": 2 * cap - eps}}
        new_curves = _root_curves(new)
        new_times = _clipping_times(new_curves, 2 * cap - eps)
        if not inherited.intersection(new_times[1:-1]):
            break
        eps /= 2
    new_knots = _knot_union(new_curves)
    if not inherited <= new_knots or len(set(new_times[1:-1])) != 2 * q - 1:
        raise AssertionError("doubling invariants failed")
    if _endpoint(new) != _endpoint(old) / (1 + delta):
        raise AssertionError("endpoint invariant failed")
    new["delta"], new["eps"] = delta, eps
    return new, new_curves


def balanced_record(raw, curves=None):
    """Counts of the construction itself (knot union of the prefix root curves)."""
    n = len(raw["d"])
    if curves is None:
        curves = _root_curves(raw)
    end = _endpoint(raw)
    valid = sorted(x for x in _knot_union(curves) if 0 < x < end)
    protected = [x for x in valid if x <= Q(1, 2)]
    return {"n": n, "endpoint": end, "knots": len(valid), "protected": len(protected),
            "knot_list": valid}


def balanced_instance(raw):
    """LaminarInstance of a balanced raw record: p = U = 1, w[order[j]] = n - j."""
    n = len(raw["d"])
    w = [0] * n
    for j, i in enumerate(raw["order"]):
        w[i] = n - j
    return build_from_nested(raw["tree"], raw["d"], [1] * n, [1] * n, w, name=f"balanced_{n}")


def raw_to_json(raw):
    def enc(node):
        if isinstance(node, int):
            return node
        return {"children": [enc(c) for c in node["children"]], "cap": str(node["cap"])}
    out = {"d": [str(v) for v in raw["d"]], "order": list(raw["order"]), "tree": enc(raw["tree"])}
    for k in ("delta", "eps"):
        if k in raw:
            out[k] = str(raw[k])
    return out


def raw_from_json(obj):
    def dec(node):
        if isinstance(node, int):
            return node
        return {"children": [dec(c) for c in node["children"]], "cap": Q(node["cap"])}
    out = {"d": [Q(v) for v in obj["d"]], "order": list(obj["order"]), "tree": dec(obj["tree"])}
    for k in ("delta", "eps"):
        if k in obj:
            out[k] = Q(obj[k])
    return out


# ---------------------------------------------------------------------- r-copies family
SCALE_SPAN = Q(1, 4)      # all copy scales lie in [1, 1 + SCALE_SPAN)


def _copy_scales(base_knots, ncopies, span=SCALE_SPAN):
    """Scale factors 1 = s_0 < s_1 < ... < s_{C-1} < 1 + span (C = ncopies); demands of copy c are
    multiplied by s_c, so its knots are x / s_c.

    s_c = 1 + (c + k / N) * span / C with the smallest k >= 0 for which {x / s_c} is disjoint from the
    knot sets of the copies before c. A value of s_c is excluded only if s_c = s_c' * x / y for some
    earlier copy c' and knots x, y; there are fewer than N = |K|^2 * C + 1 such values, so some
    k < N works and s_c stays in [1 + c * span / C, 1 + (c + 1) * span / C).

    An earlier rule, s_c = 1 + c/97 + k/(97*1009), grew without bound: from 64 copies on, the common
    domain endpoint e / s_max dropped below 1/2 and protected knots of the copies with small s_c fell
    outside the domain, so the count (n/2) log2 r was not attained.
    """
    knots = sorted(set(base_knots))
    big_n = len(knots) ** 2 * ncopies + 1
    scales, used = [], set()
    for c in range(ncopies):
        k = 0
        while True:
            s = 1 + (c + Q(k, big_n)) * span / ncopies
            cand = {x / s for x in knots}
            if not cand & used:
                break
            k += 1
            if k >= big_n:                      # impossible by the counting argument above
                raise AssertionError("no admissible scale found")
        scales.append(s)
        used |= cand
    return scales


def r_copies_family(base_raw, ncopies, span=SCALE_SPAN):
    """ncopies copies of a q-leaf balanced instance with the same q weights (r = q).

    Copy c has demands scaled by s_c (see _copy_scales), so M_c(l) = M_base(s_c * l) on [0, e / s_c],
    where e is the domain endpoint of the base instance; the knot sets of the copies are pairwise
    disjoint. Copies are joined by a perfect binary tree of resources with non-binding capacity
    (sum of U below), so the whole instance is a perfect binary laminar tree with n = q * ncopies
    leaves and M = sum_c M_c on [0, e / s_max].

    Scaled-copies lemma: the joining capacities never bind, so M separates by copy; each M_c is
    convex, so the knots of M are the union of the sets K/s_c (no slope cancellation). If these sets
    are pairwise disjoint and e / s_max > 1/2, every protected knot (l <= 1/2) of every copy is an
    interior knot of M, and M has at least ncopies * (q/2) log2 q = (n/2) log2 r protected knots.
    Disjointness is guaranteed by _copy_scales; e / s_max > 1/2 holds because s_max < 5/4 and the
    balanced family has e > 147/200, and it is asserted here.
    """
    from .frontier import weighted_frontier
    if ncopies < 1 or ncopies & (ncopies - 1):
        raise ValueError("ncopies must be a power of two")
    base = balanced_instance(base_raw)
    q = base.n
    bfront = weighted_frontier(base)
    scales = _copy_scales(bfront.xs()[1:-1], ncopies, span)
    endpoint = bfront.lmax / max(scales)
    if not endpoint > Q(1, 2):
        raise AssertionError("common domain endpoint must exceed 1/2")
    d, w, nodes, tops = [], [], [], []
    for c in range(ncopies):
        s = scales[c]
        off_leaf, off_node = len(d), len(nodes)
        d += [v * s for v in base.d]
        w += list(base.w)
        for v in base.nodes:
            ch = tuple((k, i + off_leaf) if k == "leaf" else (k, i + off_node) for k, i in v.children)
            nodes.append(Node(ch, frozenset(i + off_leaf for i in v.idx), v.C))
        tops.append(len(nodes) - 1)
    while len(tops) > 1:
        nxt = []
        for a, b in zip(tops[0::2], tops[1::2]):
            idx = nodes[a].idx | nodes[b].idx
            nodes.append(Node((("node", a), ("node", b)), idx, Q(len(idx))))   # sum U = |I_v|
            nxt.append(len(nodes) - 1)
        tops = nxt
    n = len(d)
    return LaminarInstance(d, [1] * n, [1] * n, w, nodes, name=f"rcopies_q{q}_c{ncopies}",
                           meta={"q": q, "copies": ncopies, "span": str(span),
                                 "scales": [str(v) for v in scales], "base_lmax": str(bfront.lmax),
                                 "domain_endpoint": str(endpoint)})


# ---------------------------------------------------------------------- arbitrary r (e10)
def general_r_family(base_raw, ncopies, extra, span=SCALE_SPAN):
    """r_copies_family with r = q + extra distinct weights (0 <= extra < q; extra > 0 needs >= 2 copies).

    The weights of the last copy are increased by `extra`, so the weight values are 1, ..., q + extra.
    Weight-shift identity: for every instance and every constant c >= 0, M_{w+c} = M_w + c M_1, because
    the greedy optimum of Theorem 3.2 attains all prefix ranks of the weight classes, including the rank
    of N, and therefore also maximizes delta(N). In a balanced copy p = U = 1, so y = 1 on the domain and
    M_1 is constant there (Theorem 3.1). The shift thus adds a constant to the frontier of the copy and
    keeps its knots: the instance has r distinct weights and the knots of
    r_copies_family(base_raw, ncopies), at least (n/2) floor(log2 r) of them in (0, 1/2].
    """
    inst = r_copies_family(base_raw, ncopies, span)
    q = len(base_raw["d"])
    if not 0 <= extra < q:
        raise ValueError("extra must satisfy 0 <= extra < q")
    if extra and ncopies < 2:
        raise ValueError("a weight shift needs at least two copies")
    w = list(inst.w)
    first = (ncopies - 1) * q
    for i in range(first, first + q):
        w[i] += extra
    meta = dict(inst.meta, shift=extra, shifted_copy=ncopies - 1, r=q + extra)
    return LaminarInstance(inst.d, inst.U, inst.p, w, inst.nodes,
                           name=f"generalr_q{q}_c{ncopies}_k{extra}", meta=meta)


def copy_instance(base_raw, scale, extra=0):
    """One copy of the balanced instance as a stand-alone instance: demands times `scale`,
    weights increased by `extra` (independent check of the separation in general_r_family)."""
    base = balanced_instance(base_raw)
    return LaminarInstance([v * scale for v in base.d], base.U, base.p, [v + extra for v in base.w],
                           base.nodes, name=f"copy_q{base.n}", meta={"scale": str(scale), "shift": extra})


def perfect_binary_sum_rv_bound(n, r):
    """Upper bound on sum_v r_v for a perfect binary tree with n = 2^h leaves and r distinct weights:
    sum_{j=1..h} (n / 2^j) min(r, 2^j), since the n / 2^j resources of height j have 2^j leaves each.
    For 1 <= r <= n this equals n t + n r / 2^t - r with t = floor(log2 r)."""
    if n < 1 or n & (n - 1):
        raise ValueError("n must be a power of two")
    total, size = 0, 2
    while size <= n:
        total += (n // size) * min(r, size)
        size *= 2
    return total

