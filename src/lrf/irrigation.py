"""Irrigation network seasons of the rolling-horizon study (Section 7.5 of the article), shocks, and the
laminar (source-equivalent) view of the single-terminal variant.

Network: a canal tree with node 0 the source; terminals are tree leaves; edge v runs from parent[v]
to v with efficiency eta[v]. Users take net volume through links (terminal, user, gamma, q):
gross volume at the terminal gate is z / gamma, service time z / (gamma q) seconds. Per period j:
source release <= W[j], gross volume entering edge v <= C[j][v], service time of terminal t <=
Tav[j][t]; over the season the source release <= W_season. All data are Fractions.
"""
from __future__ import annotations

import random
from fractions import Fraction

import numpy as np

from .laminar import LaminarInstance, Node

Q = Fraction
DECADE_S = 864000                     # seconds in a 10-day period
NOMINAL_DEMAND = 12500                # m3, mean of U(5000, 20000)


# ---------------------------------------------------------------------- generator
def season(rng: random.Random, n, variant, cap_mode, m=16):
    """One season of the rolling-horizon study (Section 7.5).

    variant: 'single' (one terminal per user, q common per terminal) or 'multi' (2-3 terminals per
    user, q per link). cap_mode: 'demand' (edge capacity 0.6-1.3 of the full gross demand load
    below the edge) or 'count' (0.6-1.3 of (users below) x nominal mean gross volume).

    RNG call order: tree (parent of internal nodes 1..n_int: randrange(v); parent of each terminal:
    randint(1, n_int)); eta per edge randint(900, 990)/1000; q per terminal randint(30, 120)/1000;
    per user: number of links (multi: randint(2, 3)), terminals sample(range(n_terms), k), per link
    gamma randint(800, 980)/1000 and (multi) q randint(30, 120)/1000; d[j][f] randint(5000, 20000);
    Tav[j][t] = DECADE_S * randint(70, 100)/100; per period and edge a factor randint(60, 130)/100;
    W[j] factor randint(70, 100)/100; W_season factor randint(75, 95)/100. Capacities and source
    limits are rounded to whole m3 (Python round, half to even).
    """
    n_terms = max(3, round(n / 8))
    n_int = max(1, n_terms // 2)
    parent = [-1] + [rng.randrange(v) for v in range(1, n_int + 1)]
    terminals = []
    for _ in range(n_terms):
        parent.append(rng.randint(1, n_int))
        terminals.append(len(parent) - 1)
    K = len(parent)
    eta = [Q(1)] + [Q(rng.randint(900, 990), 1000) for _ in range(1, K)]
    q_term = [Q(rng.randint(30, 120), 1000) for _ in range(n_terms)]
    links = []                                            # (terminal index, user, gamma, q)
    for f in range(n):
        k = 1 if variant == "single" else rng.randint(2, 3)
        for ti in sorted(rng.sample(range(n_terms), min(k, n_terms))):
            gamma = Q(rng.randint(800, 980), 1000)
            q = q_term[ti] if variant == "single" else Q(rng.randint(30, 120), 1000)
            links.append((ti, f, gamma, q))
    d = [[Q(rng.randint(5000, 20000)) for _ in range(n)] for _ in range(m)]
    Tav = [[DECADE_S * Q(rng.randint(70, 100), 100) for _ in range(n_terms)] for _ in range(m)]
    s = {"m": m, "n": n, "variant": variant, "cap_mode": cap_mode, "parent": parent, "eta": eta,
         "terminals": terminals, "links": links, "d": d, "Tav": Tav}
    co = coefficients(s)
    primary = {}
    for l, (ti, f, g, q) in enumerate(links):
        primary.setdefault(f, l)
    C = []
    for j in range(m):
        row = [None] * K
        for v in range(1, K):
            users = [f for f, l in primary.items() if v in co["edge_coef"][l]]
            if not users:
                continue
            factor = Q(rng.randint(60, 130), 100)
            if cap_mode == "demand":
                load = sum(d[j][f] * co["edge_coef"][primary[f]][v] for f in users)
            else:
                mean_a = sum(co["edge_coef"][primary[f]][v] for f in users) / len(users)
                load = len(users) * NOMINAL_DEMAND * mean_a
            row[v] = Q(round(factor * load))                      # whole m3
        C.append(row)
    W = [Q(round(Q(rng.randint(70, 100), 100) * sum(d[j][f] * co["beta"][primary[f]] for f in range(n))))
         for j in range(m)]
    s.update(C=C, W=W, W_season=Q(round(Q(rng.randint(75, 95), 100) * sum(W))),
             active=[[True] * len(links) for _ in range(m)])
    return s


def coefficients(s):
    """Exact per-link coefficients: beta (gross at source per net m3), edge_coef[l][v] (gross at the
    upstream end of edge v), tau (seconds per net m3), path products."""
    parent, eta, terms = s["parent"], s["eta"], s["terminals"]
    beta, edge_coef, tau, prod = [], [], [], []
    for ti, f, g, q in s["links"]:
        v = terms[ti]
        path = []
        while v > 0:
            path.append(v)
            v = parent[v]                               # bottom-up edges
        coef = {}
        vol = 1 / g
        for e in path:
            vol = vol / eta[e]
            coef[e] = vol
        beta.append(vol)
        edge_coef.append(coef)
        tau.append(1 / (g * q))
        p = Q(1)
        for e in path:
            p *= eta[e]
        prod.append(p)
    return {"beta": beta, "edge_coef": edge_coef, "tau": tau, "path_prod": prod}


# ---------------------------------------------------------------------- shocks
KINDS = ("source", "demand", "canal", "terminal_time", "closure")


def draw_shocks(rng: random.Random, s):
    """1-3 shocks with distinct reveal periods in 1..m-1.

    RNG call order: count randint(1, 3); reveal periods sample(range(1, m), count) sorted; per shock
    kind choice(KINDS), duration choice(('single', 'permanent')), then: source factor
    randint(60, 85)/100; demand factor randint(110, 130)/100 and a flag randint(0, 1) per user;
    canal node randint(1, K-1) and factor randint(50, 80)/100; terminal_time terminal
    randrange(n_terms) and factor randint(40, 80)/100; closure terminal randrange(n_terms).
    """
    m, n = s["m"], s["n"]
    K, n_terms = len(s["parent"]), len(s["terminals"])
    count = rng.randint(1, 3)
    out = []
    for r in sorted(rng.sample(range(1, m), count)):
        kind = rng.choice(KINDS)
        sh = {"s": r, "kind": kind, "duration": rng.choice(("single", "permanent"))}
        if kind == "source":
            sh["factor"] = Q(rng.randint(60, 85), 100)
        elif kind == "demand":
            sh["factor"] = Q(rng.randint(110, 130), 100)
            sh["users"] = [f for f in range(n) if rng.randint(0, 1) == 1] or [0]
        elif kind == "canal":
            sh["node"] = rng.randint(1, K - 1)
            sh["factor"] = Q(rng.randint(50, 80), 100)
        elif kind == "terminal_time":
            sh["term"] = rng.randrange(n_terms)
            sh["factor"] = Q(rng.randint(40, 80), 100)
        else:
            sh["term"] = rng.randrange(n_terms)
        out.append(sh)
    return out


def redraw_hidden(rng: random.Random, shocks, s):
    """Alternative hidden truth for the leakage test: same reveal periods, kinds and durations,
    new magnitudes (closure: the next terminal)."""
    out = []
    for sh in shocks:
        sh2 = dict(sh)
        if "factor" in sh:
            lo, hi = {"source": (60, 85), "demand": (110, 130), "canal": (50, 80),
                      "terminal_time": (40, 80)}[sh["kind"]]
            sh2["factor"] = Q(rng.randint(lo, hi), 100)
        if sh["kind"] == "closure":
            sh2["term"] = (sh["term"] + 1) % len(s["terminals"])
        out.append(sh2)
    return out


def affected(sh, m):
    return [sh["s"]] if sh["duration"] == "single" else list(range(sh["s"], m))


def apply_shocks(s, shocks, upto=None):
    """Data with the shocks revealed at or before period `upto` applied (all shocks if None)."""
    out = dict(s)
    out["d"] = [list(r) for r in s["d"]]
    out["Tav"] = [list(r) for r in s["Tav"]]
    out["C"] = [list(r) for r in s["C"]]
    out["W"] = list(s["W"])
    out["active"] = [list(r) for r in s["active"]]
    for sh in shocks:
        if upto is not None and sh["s"] > upto:
            continue
        for j in affected(sh, s["m"]):
            if sh["kind"] == "source":
                out["W"][j] = s["W"][j] * sh["factor"]
            elif sh["kind"] == "demand":
                for f in sh["users"]:
                    out["d"][j][f] = s["d"][j][f] * sh["factor"]
            elif sh["kind"] == "canal":
                if out["C"][j][sh["node"]] is not None:
                    out["C"][j][sh["node"]] = s["C"][j][sh["node"]] * sh["factor"]
            elif sh["kind"] == "terminal_time":
                out["Tav"][j][sh["term"]] = s["Tav"][j][sh["term"]] * sh["factor"]
            else:
                for l, link in enumerate(s["links"]):
                    if link[0] == sh["term"]:
                        out["active"][j][l] = False
    return out


# ---------------------------------------------------------------------- float view for the LP
LP_SCALE = 1000                       # LP volume unit = 1000 m3, LP time unit = 1000 s (rows are well scaled)


def float_view(data, scale=LP_SCALE):
    """Float data for the LP with volumes and times divided by `scale` (coefficients unchanged).
    Without scaling HiGHS stopped measurably short of the optimum on 10^6 m3 rows (development check)."""
    co = coefficients(data)
    L = len(data["links"])
    K = len(data["parent"])
    edge_rows = []
    for v in range(1, K):
        cols = [l for l in range(L) if v in co["edge_coef"][l]]
        if cols:
            edge_rows.append((v, np.array(cols), np.array([float(co["edge_coef"][l][v]) for l in cols])))
    C = np.array([[np.nan if c is None else float(c / scale) for c in row] for row in data["C"]])
    return {
        "m": data["m"], "n": data["n"], "L": L, "n_terms": len(data["terminals"]),
        "link_term": np.array([lk[0] for lk in data["links"]]), "link_user": np.array([lk[1] for lk in data["links"]]),
        "beta": np.array([float(b) for b in co["beta"]]), "tau": np.array([float(t) for t in co["tau"]]),
        "edge_rows": edge_rows, "C": C,
        "d": np.array([[float(v / scale) for v in row] for row in data["d"]]),
        "Tav": np.array([[float(v / scale) for v in row] for row in data["Tav"]]),
        "W": np.array([float(v / scale) for v in data["W"]]), "W_season": float(data["W_season"] / scale),
        "active": np.array(data["active"], dtype=bool), "scale": scale,
    }


def serviceable(F):
    """(m x n) mask: demand > 0 and at least one active link in the period."""
    has = np.zeros((F["m"], F["n"]), dtype=bool)
    for l in range(F["L"]):
        has[:, F["link_user"][l]] |= F["active"][:, l]
    return has & (F["d"] > 0)


# ---------------------------------------------------------------------- laminar view (single-terminal variant)
def laminar_remaining(data, k, src_used, p_net):
    """Source-equivalent laminar instance of the remaining horizon k..m-1 (variant 'single').

    Leaves (jj, f) -> index jj*n + f; x = g z with g = beta of the user's link; d' = g d, U' = g d
    (0 when the user cannot be served), p' = g p, weight 1/g (net-volume metric). Resources per
    period: source W_j -> canal edges C_j,v / sigma_v -> terminal time Tav q_t / prod_t. Root: the
    remaining seasonal limit W_season - src_used. src_used and p_net are converted exactly.
    """
    if data["variant"] != "single":
        raise ValueError("the laminar view needs one link per user")
    m, n = data["m"], data["n"]
    T = m - k
    co = coefficients(data)
    links = data["links"]
    link_of = {lk[1]: l for l, lk in enumerate(links)}
    g = [co["beta"][link_of[f]] for f in range(n)]
    parent, eta, terms = data["parent"], data["eta"], data["terminals"]
    K = len(parent)
    sigma = [Q(1)] * K
    for v in range(1, K):
        x, prod = parent[v], Q(1)
        while x > 0:
            prod *= eta[x]
            x = parent[x]
        sigma[v] = prod
    children = {v: [] for v in range(K)}
    for v in range(1, K):
        children[parent[v]].append(v)
    users_at = {t: [] for t in range(len(terms))}
    for f in range(n):
        users_at[links[link_of[f]][0]].append(f)
    term_of_node = {terms[t]: t for t in range(len(terms))}
    d, U, p, w = [], [], [], []
    for jj in range(T):
        j = k + jj
        for f in range(n):
            ok = data["active"][j][link_of[f]] and data["d"][j][f] > 0
            dv = g[f] * data["d"][j][f] if ok else Q(0)
            d.append(dv)
            U.append(dv)
            p.append(g[f] * max(Q(0), Q(float(p_net[jj, f]))))
            w.append(1 / g[f])
    nodes, period_refs = [], []
    for jj in range(T):
        j = k + jj

        def visit(v):
            kids = []
            for c in children[v]:
                r = visit(c)
                if r is not None:
                    kids.append(r)
            if v in term_of_node:
                t = term_of_node[v]
                leaves = tuple(("leaf", jj * n + f) for f in users_at[t])
                if leaves:
                    lk = links[link_of[users_at[t][0]]]
                    cap = data["Tav"][j][t] * lk[3] / co["path_prod"][link_of[users_at[t][0]]]
                    nodes.append(Node(leaves, frozenset(i for _, i in leaves), cap))
                    kids.append(("node", len(nodes) - 1))
            if not kids:
                return None
            idx = frozenset().union(*[nodes[c].idx for _, c in kids])
            if v == 0:
                nodes.append(Node(tuple(kids), idx, data["W"][j]))
            else:
                cap = data["C"][j][v]
                nodes.append(Node(tuple(kids), idx, None if cap is None else cap / sigma[v]))
            return ("node", len(nodes) - 1)

        period_refs.append(visit(0))
    root_cap = max(Q(0), data["W_season"] - src_used)
    nodes.append(Node(tuple(period_refs), frozenset(range(T * n)), root_cap))
    return LaminarInstance(d, U, p, w, nodes, name=f"net_k{k}")


def season_to_json(s):
    """Nominal season (all links active) as JSON; 'active' is not stored."""
    def enc(v):
        if isinstance(v, Fraction):
            return str(v)
        if isinstance(v, (list, tuple)):
            return [enc(x) for x in v]
        return v
    if not all(all(r) for r in s["active"]):
        raise ValueError("only nominal seasons are stored")
    return {k: enc(v) for k, v in s.items() if k != "active"}


def season_from_json(o):
    def dec(v):
        if isinstance(v, str):
            return Q(v)
        if isinstance(v, list):
            return [dec(x) for x in v]
        return v
    s = dict(o)
    for key in ("eta", "d", "Tav", "W", "C"):
        s[key] = dec(o[key])
    s["W_season"] = Q(o["W_season"])
    s["links"] = [(int(t), int(f), Q(g), Q(q)) for t, f, g, q in o["links"]]
    s["active"] = [[True] * len(s["links"]) for _ in range(s["m"])]
    return s


def shocks_to_json(shocks):
    return [{k: (str(v) if isinstance(v, Fraction) else v) for k, v in sh.items()} for sh in shocks]


def shocks_from_json(o):
    return [{k: (Q(v) if k == "factor" else v) for k, v in sh.items()} for sh in o]
