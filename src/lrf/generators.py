"""Seeded rational instance generators (random.Random only, integer draws only).

The order of RNG calls is part of the specification: changing it changes the
instances, so every generator documents it. All values are Fractions.
"""
from __future__ import annotations

import random
from fractions import Fraction

from .laminar import LaminarInstance, Node

Q = Fraction


# ---------------------------------------------------------------------- tree shapes
def random_merge_tree(rng: random.Random, n):
    """Start from the leaves; repeatedly merge 2 or 3 existing parts into a new node.

    RNG calls per merge: k = rng.choice((2, 3)); parts = rng.sample(current parts, min(k, #parts)).
    Returns a list of (children, idx) in postorder; for n = 1 a single node with the leaf.
    """
    parts = [("leaf", i, frozenset([i])) for i in range(n)]
    nodes = []
    if n == 1:
        return [((("leaf", 0),), frozenset([0]))]
    while len(parts) > 1:
        k = min(rng.choice((2, 3)), len(parts))
        chosen = rng.sample(range(len(parts)), k)
        chosen.sort()
        kids = [parts[c] for c in chosen]
        idx = frozenset().union(*[c[2] for c in kids])
        nodes.append((tuple((c[0], c[1]) for c in kids), idx))
        parts = [parts[c] for c in range(len(parts)) if c not in chosen]
        parts.append(("node", len(nodes) - 1, idx))
    return nodes


def shape_tree(shape, n):
    """Deterministic shapes: 'binary' (balanced halving), 'star', 'chain' (nested prefixes)."""
    if shape == "star" or n == 1:
        return [(tuple(("leaf", i) for i in range(n)), frozenset(range(n)))]
    nodes = []
    if shape == "binary":
        def build(lo, hi):                      # leaves lo..hi-1, returns child reference
            if hi - lo == 1:
                return ("leaf", lo)
            mid = (lo + hi) // 2
            a, b = build(lo, mid), build(mid, hi)
            nodes.append(((a, b), frozenset(range(lo, hi))))
            return ("node", len(nodes) - 1)
        build(0, n)
        return nodes
    if shape == "chain":
        nodes.append(((("leaf", 0), ("leaf", 1)), frozenset([0, 1])))
        for k in range(2, n):
            nodes.append(((("node", len(nodes) - 1), ("leaf", k)), frozenset(range(k + 1))))
        return nodes
    raise ValueError(f"unknown shape {shape}")


def _assemble(tree, d, U, p, w, caps, name, meta):
    nodes = [Node(ch, idx, c) for (ch, idx), c in zip(tree, caps)]
    return LaminarInstance(d, U, p, w, nodes, name=name, meta=meta)


# ---------------------------------------------------------------------- rational generator (e01)
def v2_rational(rng: random.Random, n, iteration):
    """Rational laminar instance of e01 (Section 7.2; the name v2_rational is historical).

    Even iterations use U/d in 0.4..1 and C/D in 0.3..1 (positive targets); every
    third iteration has unit weights. RNG call order: tree (random_merge_tree);
    d_i = randint(0, 10) for all i (if all zero, d_{randrange(n)} = 1); U/d ratio
    randint(a, 10)/10 for all i; p0_i = randint(0, 30)/2 for all i; g_i = randint(10, 20)/10
    for all i; weight numerators randint(1, 10) for all i (weights (k/2)/g_i, or 1);
    capacity ratios randint(b, 10)/10 per node in postorder (C_v = ratio * D_v, or
    randint(0, 10) when D_v = 0).
    """
    positive = iteration % 2 == 0
    unit = iteration % 3 == 0
    tree = random_merge_tree(rng, n)
    dint = [rng.randint(0, 10) for _ in range(n)]
    if all(v == 0 for v in dint):
        dint[rng.randrange(n)] = 1
    ratio = [Q(rng.randint(4 if positive else 0, 10), 10) for _ in range(n)]
    p0 = [Q(rng.randint(0, 30), 2) for _ in range(n)]
    g = [Q(rng.randint(10, 20), 10) for _ in range(n)]
    wk = [rng.randint(1, 10) for _ in range(n)]
    d = [g[i] * dint[i] for i in range(n)]
    U = [ratio[i] * d[i] for i in range(n)]
    p = [g[i] * p0[i] for i in range(n)]
    w = [Q(1)] * n if unit else [Q(wk[i], 2) / g[i] for i in range(n)]
    caps = []
    for _, idx in tree:
        Dv = sum((d[i] for i in idx), Q(0))
        r = Q(rng.randint(3 if positive else 0, 10), 10)
        caps.append(r * Dv if Dv > 0 else Q(rng.randint(0, 10)))
    return _assemble(tree, d, U, p, w, caps, f"v2r_{iteration}",
                     {"generator": "v2_rational", "iteration": iteration})


# ---------------------------------------------------------------------- shapes with binding capacities
def shaped(rng: random.Random, shape, n, r=None, tree=None):
    """Instances with many active capacities, for breakpoint and scaling studies.

    RNG call order: tree (random shape only); d_i = randint(1, 12); U_i = d_i * randint(6, 10)/10;
    p_i = U_i * randint(0, 12)/10; weights (distinct sample of 1..10n if r is None, otherwise
    r distinct values sample(1..10r) assigned round-robin then shuffled); per node in postorder
    a = randint(2, 10), b = randint(70, 100), C_v = max(D_v a/10, Y_v b/100), Y_v = sum min(p, U).
    """
    if tree is None:
        tree = random_merge_tree(rng, n) if shape == "random" else shape_tree(shape, n)
    d = [Q(rng.randint(1, 12)) for _ in range(n)]
    U = [d[i] * Q(rng.randint(6, 10), 10) for i in range(n)]
    p = [U[i] * Q(rng.randint(0, 12), 10) for i in range(n)]
    if r is None or r >= n:
        w = [Q(v) for v in rng.sample(range(1, 10 * n + 1), n)]
    else:
        vals = [Q(v) for v in rng.sample(range(1, 10 * r + 1), r)]
        w = [vals[i % r] for i in range(n)]
        rng.shuffle(w)
    caps = []
    for _, idx in tree:
        Dv = sum(d[i] for i in idx)
        Yv = sum(min(p[i], U[i]) for i in idx)
        a, b = rng.randint(2, 10), rng.randint(70, 100)
        caps.append(max(Dv * Q(a, 10), Yv * Q(b, 100)))
    return _assemble(tree, d, U, p, w, caps, f"{shape}_{n}_r{r if r else 'n'}",
                     {"generator": "shaped", "shape": shape, "r": r})


# ---------------------------------------------------------------------- rolling-horizon instances
def rh_instance(rng: random.Random, m=6, n=6, nb=2, quota=True):
    """Season data for the rolling-horizon experiments (d = U).

    RNG call order: d[j][i] = randint(500, 2000)/100 (period-major); Cb[j][b] = randint(40, 110)/100
    * sum of d over branch b; W[j] = randint(40, 100)/100 * sum_i d[j][i]; Q = randint(60, 100)/100
    * sum_j W[j]. Branch b contains users b, b + nb, b + 2 nb, ...
    """
    d = [[Q(rng.randint(500, 2000), 100) for _ in range(n)] for _ in range(m)]
    branches = [list(range(b, n, nb)) for b in range(nb)]
    Cb = [[Q(rng.randint(40, 110), 100) * sum(d[j][i] for i in br) for br in branches] for j in range(m)]
    W = [Q(rng.randint(40, 100), 100) * sum(d[j]) for j in range(m)]
    Qs = Q(rng.randint(60, 100), 100) * sum(W) if quota else None
    return {"m": m, "n": n, "branches": branches, "d": d, "Cb": Cb, "W": W, "Q": Qs}


def rh_shock(rng: random.Random, inst):
    """One persistent shock per season, revealed at period s.

    RNG call order: s = randint(1, m-1); kind = choice(("source", "demand", "branch")); then
    source: factor randint(60, 85)/100 on W[j], j >= s; demand: factor randint(110, 130)/100 and
    for each user a flag randint(0, 1) (at least user 0 if none), on d[j][i], j >= s; branch:
    b = randrange(nb) and factor randint(50, 80)/100 on Cb[j][b], j >= s.
    """
    m, n = inst["m"], inst["n"]
    s = rng.randint(1, m - 1)
    kind = rng.choice(("source", "demand", "branch"))
    shock = {"s": s, "kind": kind}
    if kind == "source":
        shock["factor"] = Q(rng.randint(60, 85), 100)
    elif kind == "demand":
        shock["factor"] = Q(rng.randint(110, 130), 100)
        users = [i for i in range(n) if rng.randint(0, 1) == 1]
        shock["users"] = users or [0]
    else:
        shock["branch"] = rng.randrange(len(inst["branches"]))
        shock["factor"] = Q(rng.randint(50, 80), 100)
    return shock


def apply_shock(inst, shock):
    """True season data after the shock (a new dict)."""
    out = {k: (v if not isinstance(v, list) else [list(r) if isinstance(r, list) else r for r in v])
           for k, v in inst.items()}
    s, kind = shock["s"], shock["kind"]
    for j in range(s, inst["m"]):
        if kind == "source":
            out["W"][j] = inst["W"][j] * shock["factor"]
        elif kind == "demand":
            for i in shock["users"]:
                out["d"][j][i] = inst["d"][j][i] * shock["factor"]
        else:
            out["Cb"][j][shock["branch"]] = inst["Cb"][j][shock["branch"]] * shock["factor"]
    return out


def rh_to_json(inst):
    def enc(v):
        if isinstance(v, list):
            return [enc(x) for x in v]
        if isinstance(v, Fraction):
            return str(v)
        return v
    return {k: enc(v) for k, v in inst.items()}


def rh_from_json(obj):
    out = dict(obj)
    out["d"] = [[Q(x) for x in row] for row in obj["d"]]
    out["Cb"] = [[Q(x) for x in row] for row in obj["Cb"]]
    out["W"] = [Q(x) for x in obj["W"]]
    out["Q"] = None if obj["Q"] is None else Q(obj["Q"])
    return out
