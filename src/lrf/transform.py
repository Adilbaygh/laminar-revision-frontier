"""Theorem 5.1: fixed-route lossy tree -> source-equivalent laminar instance, (5.1)-(5.2).

Node 0 is the source; edge v (v >= 1) runs from parent[v] to v with efficiency eta[v].
cap[v] limits the gross volume entering edge v at its upstream end; cap[0] = W limits the
source release. User i takes net volume z_i at node t(i) with local efficiency gamma_i.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from .laminar import LaminarInstance, Node
from .pwl import as_q

Q = Fraction


@dataclass
class LossyTree:
    parent: tuple
    eta: tuple
    cap: tuple
    user_node: tuple
    gamma: tuple
    dz: tuple
    Uz: tuple
    pz: tuple
    wz: tuple

    @property
    def K(self):
        return len(self.parent)

    @property
    def n(self):
        return len(self.user_node)

    def path_to_root(self, v):
        out = []
        while v > 0:
            out.append(v)
            v = self.parent[v]
        return out                                   # edges from v up to the root's child

    def g(self):
        """(5.1): g_i = 1 / (gamma_i * prod of eta along the route to t(i))."""
        out = []
        for i in range(self.n):
            prod = Q(1)
            for e in self.path_to_root(self.user_node[i]):
                prod *= self.eta[e]
            out.append(1 / (self.gamma[i] * prod))
        return out

    def sigma(self):
        """sigma_v: product of eta from the source to the upstream end of edge v (sigma_0 = 1)."""
        s = [Q(1)] * self.K
        for v in range(1, self.K):
            prod = Q(1)
            for e in self.path_to_root(self.parent[v]):
                prod *= self.eta[e]
            s[v] = prod
        return s

    def users_below(self, v):
        return [i for i in range(self.n) if v == 0 or v in self.path_to_root(self.user_node[i])]

    def to_json(self):
        return {k: [None if x is None else (str(x) if isinstance(x, Fraction) else x) for x in getattr(self, k)]
                for k in ("parent", "eta", "cap", "user_node", "gamma", "dz", "Uz", "pz", "wz")}

    @staticmethod
    def from_json(obj):
        conv = lambda xs: tuple(None if x is None else Q(x) for x in xs)
        return LossyTree(tuple(obj["parent"]), conv(obj["eta"]), conv(obj["cap"]), tuple(obj["user_node"]),
                         conv(obj["gamma"]), conv(obj["dz"]), conv(obj["Uz"]), conv(obj["pz"]), conv(obj["wz"]))


# ---------------------------------------------------------------------- (5.1)-(5.2)
def to_source_instance(tree: LossyTree):
    """Laminar instance in source-equivalent volumes x = g z, with caps C_v / sigma_v (Section 5.1 and (5.2))."""
    g, sig = tree.g(), tree.sigma()
    d = [g[i] * tree.dz[i] for i in range(tree.n)]
    U = [g[i] * tree.Uz[i] for i in range(tree.n)]
    p = [g[i] * tree.pz[i] for i in range(tree.n)]
    w = [tree.wz[i] / g[i] for i in range(tree.n)]
    children = {v: [] for v in range(tree.K)}
    for v in range(1, tree.K):
        children[tree.parent[v]].append(v)
    direct = {v: [] for v in range(tree.K)}
    for i in range(tree.n):
        direct[tree.user_node[i]].append(i)
    nodes, ref = [], {}

    def visit(v):                                   # returns child reference or None (no users below)
        kids = []
        for c in children[v]:
            r = visit(c)
            if r is not None:
                kids.append(r)
        kids += [("leaf", i) for i in direct[v]]
        if not kids:
            return None
        idx = frozenset().union(*[nodes[k].idx if t == "node" else {k} for t, k in kids])
        cap = tree.cap[v]
        nodes.append(Node(tuple(kids), idx, None if cap is None else cap / sig[v]))
        ref[v] = len(nodes) - 1
        return ("node", len(nodes) - 1)

    visit(0)
    inst = LaminarInstance(d, U, p, w, nodes, name="lossy", meta={"source_equivalent": True})
    return inst, g


def from_source(x, g):
    return tuple(x[i] / g[i] for i in range(len(g)))


def gross_loads(tree: LossyTree, z):
    """Exact gross volume at the upstream end of every edge (and the source release), computed
    edge by edge along each user's route, without using g or sigma."""
    loads = [Q(0)] * tree.K
    for i in range(tree.n):
        vol = z[i] / tree.gamma[i]                   # gross volume leaving terminal t(i) towards user i
        loads_i = {}
        for e in tree.path_to_root(tree.user_node[i]):   # bottom-up
            vol = vol / tree.eta[e]                  # volume entering edge e at its upstream end
            loads_i[e] = vol
        for e, v in loads_i.items():
            loads[e] += v
        loads[0] += vol                              # source release for user i
    return loads


def net_max_violation(tree: LossyTree, ell, z):
    ell = as_q(ell)
    loads = gross_loads(tree, z)
    worst = Q(0)
    for i in range(tree.n):
        worst = max(worst, ell * tree.dz[i] - z[i], z[i] - tree.Uz[i])
    for v in range(tree.K):
        if tree.cap[v] is not None:
            worst = max(worst, loads[v] - tree.cap[v])
    return worst


def net_objective(tree: LossyTree, z):
    return sum(tree.wz[i] * abs(z[i] - tree.pz[i]) for i in range(tree.n))


def direct_net_lp(tree: LossyTree, ell, weights=None):
    """Direct LP in net volumes with row coefficients built along each route (float)."""
    ell = as_q(ell)
    n = tree.n
    w = tree.wz if weights is None else weights
    coef = np.zeros((tree.K, n))
    for i in range(n):
        vol = 1.0 / float(tree.gamma[i])
        for e in tree.path_to_root(tree.user_node[i]):
            vol /= float(tree.eta[e])
            coef[e, i] = vol
        coef[0, i] = vol
    rows = [v for v in range(tree.K) if tree.cap[v] is not None and coef[v].any()]
    A = coef[rows]
    I = np.eye(n)
    A_ub = np.vstack([np.hstack([A, np.zeros((len(rows), n))]), np.hstack([I, -I]), np.hstack([-I, -I])])
    pz = np.array([float(v) for v in tree.pz])
    b_ub = np.concatenate([[float(tree.cap[v]) for v in rows], pz, -pz])
    bounds = [(float(ell * tree.dz[i]), float(tree.Uz[i])) for i in range(n)] + [(0, None)] * n
    c = np.concatenate([np.zeros(n), [float(v) for v in w]])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    return {"status": int(res.status), "value": float(res.fun) if res.status == 0 else None,
            "z": res.x[:n] if res.status == 0 else None}


# ---------------------------------------------------------------------- generators
def lossy_tree_v2(rng: random.Random):
    """Random lossy tree for the check of Theorem 5.1 (e03; the name lossy_tree_v2 is historical).

    RNG call order: K = randint(2, 8) tree nodes; parent[v] = randrange(v) for v = 1..K-1;
    n = randint(2, 14) users; user nodes randint(1, K-1); eta[v] = randint(5, 10)/10 (v >= 1);
    gamma_i = randint(5, 10)/10; dz_i = randint(1, 10); U/d = randint(5, 10)/10; pz_i = randint(0, 25)/2;
    wz_i = randint(1, 6)/2; capacity ratios randint(3, 10)/10 for v = 0..K-1 (applied to the
    source-equivalent demand below v; the physical cap is sigma_v times that).
    """
    K = rng.randint(2, 8)
    parent = [-1] + [rng.randrange(v) for v in range(1, K)]
    n = rng.randint(2, 14)
    user_node = [rng.randint(1, K - 1) for _ in range(n)]
    eta = [Q(1)] + [Q(rng.randint(5, 10), 10) for _ in range(1, K)]
    gamma = [Q(rng.randint(5, 10), 10) for _ in range(n)]
    dz = [Q(rng.randint(1, 10)) for _ in range(n)]
    Uz = [dz[i] * Q(rng.randint(5, 10), 10) for i in range(n)]
    pz = [Q(rng.randint(0, 25), 2) for _ in range(n)]
    wz = [Q(rng.randint(1, 6), 2) for _ in range(n)]
    ratios = [Q(rng.randint(3, 10), 10) for _ in range(K)]
    tree = LossyTree(tuple(parent), tuple(eta), tuple([None] * K), tuple(user_node), tuple(gamma),
                     tuple(dz), tuple(Uz), tuple(pz), tuple(wz))
    g, sig = tree.g(), tree.sigma()
    cap = []
    for v in range(K):
        below = tree.users_below(v)
        load = sum((g[i] * dz[i] for i in below), Q(0))
        cap.append(sig[v] * ratios[v] * load if below else None)
    tree.cap = tuple(cap)
    return tree


def lossy_tree_irrigation(rng: random.Random):
    """Irrigation-like lossy tree for Theorem 5.2 and the metric study of Section 7.4: eta in 0.90..0.99, gamma in 0.80..0.98.

    RNG call order: K = randint(8, 15); parent[v] = randrange(v); eta[v] = randint(90, 99)/100;
    for every childless node v >= 1 (increasing v): randint(1, 3) users with gamma = randint(800, 980)/1000;
    dz = randint(500, 2000)/100; pz = dz * randint(60, 100)/100; Uz = dz; wz = 1;
    per edge v >= 1: binding = randint(0, 1), factor randint(60, 95)/100 if binding else 6/5,
    cap = factor * gross planned load; source cap W = randint(70, 100)/100 * source-equivalent plan.
    """
    K = rng.randint(8, 15)
    parent = [-1] + [rng.randrange(v) for v in range(1, K)]
    eta = [Q(1)] + [Q(rng.randint(90, 99), 100) for _ in range(1, K)]
    has_child = [False] * K
    for v in range(1, K):
        has_child[parent[v]] = True
    user_node, gamma = [], []
    for v in range(1, K):
        if not has_child[v]:
            for _ in range(rng.randint(1, 3)):
                user_node.append(v)
                gamma.append(Q(rng.randint(800, 980), 1000))
    n = len(user_node)
    dz = [Q(rng.randint(500, 2000), 100) for _ in range(n)]
    pz = [dz[i] * Q(rng.randint(60, 100), 100) for i in range(n)]
    tree = LossyTree(tuple(parent), tuple(eta), tuple([None] * K), tuple(user_node), tuple(gamma),
                     tuple(dz), tuple(dz), tuple(pz), tuple([Q(1)] * n))
    loads = gross_loads(tree, pz)
    cap = [None] * K
    for v in range(1, K):
        binding = rng.randint(0, 1)
        factor = Q(rng.randint(60, 95), 100) if binding else Q(6, 5)
        cap[v] = factor * loads[v] if loads[v] > 0 else None
    cap[0] = Q(rng.randint(70, 100), 100) * loads[0]
    tree.cap = tuple(cap)
    return tree
