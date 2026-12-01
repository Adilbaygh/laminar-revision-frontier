"""Supplementary check, not reported in the article: the weighted formula (3.3) on a network
polymatroid (multi-terminal, lossless, user-level metric).

Deliverable vectors x (x_f = sum_t z_tf over links (t, f)) form a polymatroid. With
L(l) deliverable and y of (2.4), the residual rank is
    H(S) = maxflow(user caps u_f = y_f for f in S, L_f otherwise) - L(N),
computed exactly with Edmonds-Karp on Fractions, and
    M_w(l) = sum_f w_f(|y_f - p_f| + y_f - L_f) - sum_j (w_j - w_{j+1}) H(S_j).
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from .pwl import as_q

Q = Fraction


@dataclass
class Network:
    parent: tuple          # tree nodes, 0 = source
    edge_cap: tuple        # edge_cap[v]: capacity of edge parent[v] -> v (v >= 1); edge_cap[0] = source cap W
    links: tuple           # (terminal node t, user f)
    link_cap: tuple
    d: tuple
    U: tuple
    p: tuple
    w: tuple

    @property
    def K(self):
        return len(self.parent)

    @property
    def F(self):
        return len(self.d)

    def to_json(self):
        enc = lambda xs: [str(x) for x in xs]
        return {"parent": list(self.parent), "edge_cap": enc(self.edge_cap), "links": [list(l) for l in self.links],
                "link_cap": enc(self.link_cap), "d": enc(self.d), "U": enc(self.U), "p": enc(self.p),
                "w": enc(self.w)}

    @staticmethod
    def from_json(obj):
        dec = lambda xs: tuple(Q(x) for x in xs)
        return Network(tuple(obj["parent"]), dec(obj["edge_cap"]), tuple(tuple(l) for l in obj["links"]),
                       dec(obj["link_cap"]), dec(obj["d"]), dec(obj["U"]), dec(obj["p"]), dec(obj["w"]))


def max_flow(net: Network, user_cap):
    """Exact max flow: super-source -> node 0 (cap W) -> tree edges -> links -> users -> sink."""
    K, F = net.K, net.F
    S, T = K + F, K + F + 1
    cap = {}
    adj = {u: set() for u in range(K + F + 2)}

    def arc(a, b, c):
        cap[(a, b)] = cap.get((a, b), Q(0)) + c
        cap.setdefault((b, a), Q(0))
        adj[a].add(b)
        adj[b].add(a)

    arc(S, 0, net.edge_cap[0])
    for v in range(1, K):
        arc(net.parent[v], v, net.edge_cap[v])
    for (t, f), c in zip(net.links, net.link_cap):
        arc(t, K + f, c)
    for f in range(F):
        arc(K + f, T, user_cap[f])
    order = {u: sorted(adj[u]) for u in adj}
    flow = Q(0)
    while True:
        prev = {S: None}
        dq = deque([S])
        while dq and T not in prev:
            a = dq.popleft()
            for b in order[a]:
                if b not in prev and cap[(a, b)] > 0:
                    prev[b] = a
                    dq.append(b)
        if T not in prev:
            return flow
        aug, b = None, T
        while prev[b] is not None:
            a = prev[b]
            aug = cap[(a, b)] if aug is None else min(aug, cap[(a, b)])
            b = a
        b = T
        while prev[b] is not None:
            a = prev[b]
            cap[(a, b)] -= aug
            cap[(b, a)] += aug
            b = a
        flow += aug


def deliverable(net: Network, x):
    return max_flow(net, x) == sum(x)


def formula_value(net: Network, ell):
    """(3.3) with the network residual rank; returns (value, list of H(S_j))."""
    ell = as_q(ell)
    L = [ell * v for v in net.d]
    if not deliverable(net, L):
        raise ValueError("floor not deliverable at this l")
    y = [min(net.U[f], max(net.p[f], L[f])) for f in range(net.F)]
    base = sum(net.w[f] * (abs(y[f] - net.p[f]) + y[f] - L[f]) for f in range(net.F))
    levels = sorted(set(net.w), reverse=True) + [Q(0)]
    total, Hs = base, []
    for j in range(len(levels) - 1):
        u = [y[f] if net.w[f] >= levels[j] else L[f] for f in range(net.F)]
        H = max_flow(net, u) - sum(L)
        Hs.append(H)
        total -= (levels[j] - levels[j + 1]) * H
    return total, Hs


def _rows(net: Network):
    nl = len(net.links)

    def below(v, t):
        while t > 0:
            if t == v:
                return True
            t = net.parent[t]
        return v == 0

    R = np.array([[1.0 if below(v, t) else 0.0 for (t, _) in net.links] for v in range(net.K)])
    caps = np.array([float(c) for c in net.edge_cap])
    Ux = np.array([[1.0 if f2 == f else 0.0 for (_, f2) in net.links] for f in range(net.F)])
    return R, caps, Ux, nl


def direct_lp(net: Network, ell):
    """min sum w|x - p|  s.t. tree rows, x = Ux z in [l d, U], 0 <= z <= link caps (float)."""
    ell = as_q(ell)
    R, caps, Ux, nl = _rows(net)
    F = net.F
    I = np.eye(F)
    Z = np.zeros((F, F))
    A = np.vstack([np.hstack([R, np.zeros((net.K, F))]), np.hstack([Ux, Z]), np.hstack([-Ux, Z]),
                   np.hstack([Ux, -I]), np.hstack([-Ux, -I])])
    p = np.array([float(v) for v in net.p])
    b = np.concatenate([caps, [float(v) for v in net.U], [-float(ell * v) for v in net.d], p, -p])
    c = np.concatenate([np.zeros(nl), [float(v) for v in net.w]])
    bounds = [(0, float(cv)) for cv in net.link_cap] + [(0, None)] * F
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    return float(res.fun) if res.status == 0 else None


def lmax_lp(net: Network):
    R, caps, Ux, nl = _rows(net)
    F = net.F
    c = np.zeros(nl + 1)
    c[-1] = -1
    A = np.vstack([np.hstack([R, np.zeros((net.K, 1))]), np.hstack([Ux, np.zeros((F, 1))]),
                   np.hstack([-Ux, np.array([[float(v)] for v in net.d])])])
    b = np.concatenate([caps, [float(v) for v in net.U], np.zeros(F)])
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(0, float(cv)) for cv in net.link_cap] + [(0, 1)], method="highs")
    return -float(res.fun) if res.status == 0 else None


def rational_targets(net: Network, rng: random.Random):
    """Exact targets l: 0, a random rational fraction of the LP domain end, and 0.999 of it,
    each confirmed deliverable by exact max flow (halved until deliverable)."""
    lmx = lmax_lp(net)
    out = [Q(0)]
    if lmx is None or lmx <= 1e-9:
        return out
    base = Q(int(lmx * 10**6), 10**6)
    for frac in (Q(rng.randint(1, 999), 1000), Q(999, 1000)):
        ell = base * frac
        while ell > 0 and not deliverable(net, [ell * v for v in net.d]):
            ell /= 2
        if ell > 0 and all(ell * net.d[f] <= net.U[f] for f in range(net.F)):
            out.append(ell)
    return out


def network_instance(rng: random.Random):
    """Random multi-terminal lossless network.

    RNG call order: K = randint(6, 12); parent[v] = randrange(v); F = randint(4, 9); for each user
    k = randint(1, 3) terminals sampled from the childless nodes; d_f = randint(2, 12);
    U_f = d_f * randint(6, 10)/10; p_f = randint(0, 24)/2; w_f = randint(1, 10)/2; link caps
    randint(3, 12); edge caps randint(4, 10)/10 * (sum of d over users linked below), source
    cap randint(4, 10)/10 * sum d.
    """
    K = rng.randint(6, 12)
    parent = [-1] + [rng.randrange(v) for v in range(1, K)]
    has_child = [False] * K
    for v in range(1, K):
        has_child[parent[v]] = True
    terms = [v for v in range(1, K) if not has_child[v]]
    F = rng.randint(4, 9)
    links = []
    for f in range(F):
        k = min(len(terms), rng.randint(1, 3))
        for t in sorted(rng.sample(terms, k)):
            links.append((t, f))
    d = [Q(rng.randint(2, 12)) for _ in range(F)]
    U = [d[f] * Q(rng.randint(6, 10), 10) for f in range(F)]
    p = [Q(rng.randint(0, 24), 2) for _ in range(F)]
    w = [Q(rng.randint(1, 10), 2) for _ in range(F)]
    link_cap = [Q(rng.randint(3, 12)) for _ in links]

    def users_below(v):
        out = set()
        for (t, f) in links:
            x = t
            while x > 0 and x != v:
                x = parent[x]
            if x == v:
                out.add(f)
        return out

    edge_cap = [Q(rng.randint(4, 10), 10) * sum(d)]
    for v in range(1, K):
        below = users_below(v)
        edge_cap.append(Q(rng.randint(4, 10), 10) * sum((d[f] for f in below), Q(0)))
    return Network(tuple(parent), tuple(edge_cap), tuple(links), tuple(link_cap),
                   tuple(d), tuple(U), tuple(p), tuple(w))
