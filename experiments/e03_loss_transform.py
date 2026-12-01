"""e03: Theorem 5.1 on fixed-route lossy trees, Theorem 5.2 and the metric study (Section 7.4).

Exact: the source-equivalent frontier, mapped back by z = x/g, is feasible in net units and its
net cost equals M at every tested target. Float: the direct net LP (independent rows).
Metric study (pure repair, l = 0): with the net metric (w^z = 1, so w = 1/g) the greedy optimum
is computed exactly (unique when the g are distinct; ties are counted and broken by index); the
share of the removed source-equivalent excess
borne by the ceil(n/4) lossiest users is compared with their share of the planned volume. With the
source-equivalent metric (w = 1) the optimum is a face; its range is measured by LP.
Check of Theorem 5.2 (net-metric repair = lossiest-first source-equivalent minimal repair): at l = 0, l_max/2
and l_max, the exact net optimum is compared with the rank formula on every threshold upper set
{g >= tau}; with tied g a second tie-breaking is checked as well; an LP gives an independent
float check of the minimum over the source-equivalent minimal repairs.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from lrf import frontier as F
from lrf import recover as R
from lrf import transform as T
from lrf.laminar import LaminarInstance
from lrf.store import dump_json

from .common import SEED_POINTS, Config, Timer, float_stats, lossy_sets, qval, rel_err, summary_q

Q = Fraction


def _tail(g):
    n = len(g)
    k = math.ceil(n / 4)
    order = sorted(range(n), key=lambda i: (-g[i], i))
    return set(order[:k])


def _source_equivalent_range(inst: LaminarInstance, tail):
    """min/max of the tail share of the removed excess over all optimal repairs with w = 1 (l = 0)."""
    n = inst.n
    A = []
    caps = []
    for v in inst.nodes:
        if v.C is not None:
            A.append([1.0 if i in v.idx else 0.0 for i in range(n)])
            caps.append(float(v.C))
    A = np.array(A)
    p = np.array([float(v) for v in inst.p])
    U = np.array([float(v) for v in inst.U])
    top = np.minimum(p, U)
    # min repair: max sum x over 0 <= x <= min(p, U), A x <= C  (cost = sum(p) - sum(x))
    res = linprog(-np.ones(n), A_ub=A, b_ub=caps, bounds=[(0, top[i]) for i in range(n)], method="highs")
    xmax = -res.fun
    removed = float(p.sum() - xmax)
    if removed <= 1e-9:
        return None
    A2 = np.vstack([A, -np.ones((1, n))])
    b2 = np.concatenate([caps, [-(xmax - 1e-9 * max(1.0, xmax))]])
    out = []
    for sgn in (1.0, -1.0):
        c = np.zeros(n)
        for i in tail:
            c[i] = sgn                                 # min (or max) of sum_tail x
        r = linprog(c, A_ub=A2, b_ub=b2, bounds=[(0, top[i]) for i in range(n)], method="highs")
        tail_x = sum(r.x[i] for i in tail)
        out.append((float(sum(p[i] for i in tail)) - tail_x) / removed)
    return min(out), max(out)


def _exact_extreme_shares(inst: LaminarInstance, tail, p_total, removed):
    """Exact min/max of the tail share of the removed excess over all source-equivalent minimal
    repairs at l = 0. Minimal repairs are the bases of the polymatroid {0 <= x <= min(p, U), caps};
    the greedy with tail users last (first) minimises (maximises) x(tail) over the bases."""
    out = []
    for tail_w, other_w in ((1, 2), (2, 1)):
        w = [tail_w if i in tail else other_w for i in range(inst.n)]
        x = R.recover_greedy(LaminarInstance(inst.d, inst.U, inst.p, w, inst.nodes, name="se_extreme"), Q(0))
        out.append(sum(inst.p[i] - x[i] for i in tail) / removed)
    return out[0], out[1]                              # (max share, min share)


def _greedy_order(inst: LaminarInstance, ell, order):
    """Polymatroid greedy along an explicit user order (the loop of lrf.recover.recover_greedy)."""
    L, y = inst.L(ell), inst.y(ell)
    anc = inst.ancestors()
    load = [sum((L[i] for i in v.idx), Q(0)) for v in inst.nodes]
    x = list(L)
    for i in order:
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


def _rank(inst: LaminarInstance, ell, A):
    """r_l(A) = max{x(A): L <= x <= y, laminar caps} by the bottom-up formula of Lemma 2.3(b):
    leaf values y_i (i in A) or L_i (i not in A), F_v = min(C_v, sum of children); r = F_root - L(N \\ A).
    Independent of the greedy order."""
    L, y = inst.L(ell), inst.y(ell)
    F = []
    for v in inst.nodes:
        s = sum((((y[k] if k in A else L[k]) if kind == "leaf" else F[k]) for kind, k in v.children), Q(0))
        F.append(s if v.C is None else min(v.C, s))
    return F[inst.root] - sum((L[i] for i in range(inst.n) if i not in A), Q(0))


def _threshold_sets(g):
    """Upper sets {i: g_i >= tau} for every distinct value tau of g except the smallest (that one is N)."""
    n = len(g)
    return [frozenset(i for i in range(n) if g[i] >= tau) for tau in sorted(set(g))[1:]]


def _h8b_level(inst: LaminarInstance, g, ell, xs):
    """Exact checks of Theorem 5.2 at level ell for the repairs in xs: each is a source-equivalent minimal repair
    (x(N) = r(N)) and has the least x(S) over those repairs, r(N) - r(N \\ S), on every threshold set S."""
    allu = frozenset(range(inst.n))
    rN = _rank(inst, ell, allu)
    sets = _threshold_sets(g)
    mins = [rN - _rank(inst, ell, allu - S) for S in sets]
    base_fail = set_checks = set_fail = 0
    for x in xs:
        if sum(x) != rN:
            base_fail += 1
        for S, lo in zip(sets, mins):
            set_checks += 1
            if sum(x[i] for i in S) != lo:
                set_fail += 1
    return {"rN": rN, "sets": sets, "mins": mins, "base_fail": base_fail, "set_checks": set_checks,
            "set_fail": set_fail}


def _lp_min_over_bases(inst: LaminarInstance, ell, sets):
    """Float LP (independent of the polymatroid formulas): max x(N) over P_l, then min x(S) over the
    maximisers, for every S in sets. Returns (max x(N), [min x(S)])."""
    n = inst.n
    L = [float(v) for v in inst.L(ell)]
    y = [float(v) for v in inst.y(ell)]
    A, caps = [], []
    for v in inst.nodes:
        if v.C is not None:
            A.append([1.0 if i in v.idx else 0.0 for i in range(n)])
            caps.append(float(v.C))
    A = np.array(A) if A else np.zeros((0, n))
    bounds = [(L[i], y[i]) for i in range(n)]
    res = linprog(-np.ones(n), A_ub=A if len(caps) else None, b_ub=caps if caps else None, bounds=bounds,
                  method="highs")
    xmax = -res.fun
    A2 = np.vstack([A, -np.ones((1, n))])
    b2 = np.concatenate([np.array(caps, dtype=float), [-(xmax - 1e-10 * max(1.0, abs(xmax)))]])
    out = []
    for S in sets:
        c = np.array([1.0 if i in S else 0.0 for i in range(n)])
        r = linprog(c, A_ub=A2, b_ub=b2, bounds=bounds, method="highs")
        out.append(r.fun)
    return xmax, out


def run(cfg: Config):
    timer = Timer()
    rng = random.Random(SEED_POINTS)
    v2_trees, irr_trees = lossy_sets(cfg)
    # ------------------------------------------------------------ Theorem 5.1 mapping
    checks = fails = 0
    lp_err = []
    weights_r = []
    for tree in v2_trees:
        inst, g = T.to_source_instance(tree)
        front = F.weighted_frontier(inst)
        weights_r.append(len(set(inst.w)))
        targets = [Q(0), front.lmax * Q(rng.randint(1, 999), 1000), front.lmax]
        for ell in targets:
            x = R.recover_greedy(inst, ell)
            z = T.from_source(x, g)
            checks += 1
            if T.net_max_violation(tree, ell, z) > 0 or T.net_objective(tree, z) != front.value(ell):
                fails += 1
            lp = T.direct_net_lp(tree, ell)
            lp_err.append(rel_err(lp["value"], front.value(ell)))
    # ------------------------------------------------------------ metric study at l = 0
    net_share, plan_share, se_lo, se_hi, ninst, ties = [], [], [], [], 0, 0
    se_hi_exact, se_lo_exact = [], []
    net_equals_max = net_below_max_tie = net_below_max_other = 0
    h8b = {"levels": ["0", "l_max/2", "l_max"], "trees": 0, "repairs_checked": 0, "base_failures": 0,
           "threshold_set_checks": 0, "threshold_set_failures": 0, "tied_trees": 0,
           "tie_variant_objective_differs": 0, "tail_is_threshold_set": 0,
           "tail_is_threshold_set_and_net_share_equals_max": 0, "tail_boundary_tie": 0,
           "tail_last_tiebreak_is_net_optimal": 0, "tail_last_tiebreak_share_equals_max": 0,
           "rank_formula_max_share_equals_greedy_max_share": 0}
    lp_err_rN, lp_err_sets, lp_checks = [], [], 0
    for tree in irr_trees:
        inst, g = T.to_source_instance(tree)
        tail = _tail(g)
        if len(set(g)) < len(g):
            ties += 1
        x = R.recover_greedy(inst, Q(0))                 # exact greedy optimum (ties broken by index)
        cut = [max(Q(0), inst.p[i] - x[i]) for i in range(inst.n)]
        total = sum(cut)
        if total == 0:
            continue
        ninst += 1
        net_share.append(sum(cut[i] for i in tail) / total)
        plan_share.append(sum(inst.p[i] for i in tail) / sum(inst.p))
        hi, lo = _exact_extreme_shares(inst, tail, sum(inst.p), total)
        se_hi_exact.append(hi)
        se_lo_exact.append(lo)
        boundary_tie = min(g[i] for i in tail) in {g[i] for i in range(inst.n) if i not in tail}
        if net_share[-1] == hi:
            net_equals_max += 1
        elif boundary_tie:
            net_below_max_tie += 1
        else:
            net_below_max_other += 1
        # ---------------- Theorem 5.2: every level, every threshold upper set {g >= tau}, both tie-breaks
        h8b["trees"] += 1
        tied = len(set(g)) < len(g)
        h8b["tied_trees"] += int(tied)
        lm = inst.lmax()
        for ell in (Q(0), lm / 2, lm):
            xs = [R.recover_greedy(inst, ell)]                   # net optimum, ties by increasing index
            if tied:                                             # second net optimum: ties by decreasing index
                alt = _greedy_order(inst, ell, sorted(range(inst.n), key=lambda i: (g[i], -i)))
                if R.objective(inst, alt) != R.objective(inst, xs[0]):
                    h8b["tie_variant_objective_differs"] += 1
                xs.append(alt)
            chk = _h8b_level(inst, g, ell, xs)
            h8b["repairs_checked"] += len(xs)
            h8b["base_failures"] += chk["base_fail"]
            h8b["threshold_set_checks"] += chk["set_checks"]
            h8b["threshold_set_failures"] += chk["set_fail"]
            if ell != lm:                                        # independent float check by LP
                xmax, lp_mins = _lp_min_over_bases(inst, ell, chk["sets"])
                scale = max(1.0, float(chk["rN"]))
                lp_err_rN.append(abs(xmax - float(chk["rN"])) / scale)
                for a, b in zip(lp_mins, chk["mins"]):
                    lp_err_sets.append(abs(a - float(b)) / scale)
                    lp_checks += 1
            if ell == 0:                                         # tail of the metric study (Section 7.4)
                allu = frozenset(range(inst.n))
                hi_rank = (sum(inst.p[i] for i in tail) - (chk["rN"] - _rank(inst, ell, allu - frozenset(tail)))) / total
                h8b["rank_formula_max_share_equals_greedy_max_share"] += int(hi_rank == hi)
                if boundary_tie:
                    h8b["tail_boundary_tie"] += 1
                else:
                    h8b["tail_is_threshold_set"] += 1
                    h8b["tail_is_threshold_set_and_net_share_equals_max"] += int(net_share[-1] == hi)
                by_g = sorted(range(inst.n), key=lambda i: (g[i], i))
                xtl = _greedy_order(inst, ell, [i for i in by_g if i not in tail] + [i for i in by_g if i in tail])
                h8b["tail_last_tiebreak_is_net_optimal"] += int(R.objective(inst, xtl) == R.objective(inst, xs[0]))
                h8b["tail_last_tiebreak_share_equals_max"] += int(sum(inst.p[i] - xtl[i] for i in tail) / total == hi)
        se_inst = LaminarInstance(inst.d, inst.U, inst.p, [1] * inst.n, inst.nodes, name="se")
        rng_ = _source_equivalent_range(se_inst, tail)
        if rng_ is not None:
            se_lo.append(rng_[0])
            se_hi.append(rng_[1])
    diffs = [a - b for a, b in zip(net_share, plan_share)]
    exact = {
        "experiment": "e03_loss_transform", "quick": cfg.quick,
        "mapping": {"trees": len(v2_trees), "checks": checks, "failures": fails,
                    "distinct_weights_after_mapping": summary_q([Q(r) for r in weights_r])},
        "metric_study": {"trees": len(irr_trees), "trees_with_repair": ninst, "trees_with_tied_g": ties,
                         "tail_definition": "ceil(n/4) users with the largest g (ties by index)",
                         "net_metric_tail_share_of_removed": summary_q(net_share),
                         "tail_share_of_plan": summary_q(plan_share),
                         "difference_net_minus_plan": summary_q(diffs),
                         "trees_where_net_share_exceeds_plan_share": sum(1 for v in diffs if v > 0),
                         "source_equivalent_exact_range": {"max_share": summary_q(se_hi_exact),
                                                           "min_share": summary_q(se_lo_exact)},
                         "net_share_equals_max_over_source_equivalent_optima": net_equals_max,
                         "net_share_below_max_with_tie_at_tail_boundary": net_below_max_tie,
                         "net_share_below_max_other": net_below_max_other,
                         "h8b_theorem": h8b,
                         "per_tree": [{"net_share": qval(a), "plan_share": qval(b)}
                                      for a, b in zip(net_share, plan_share)]},
    }
    flt = {
        "experiment": "e03_loss_transform", "quick": cfg.quick,
        "direct_net_lp_vs_exact_rel": float_stats(lp_err),
        "acceptance": {"rel_tol": 1e-7, "lp_ok": max(lp_err) <= 1e-7},
        "h8b_lp_check": {"levels": ["0", "l_max/2"], "threshold_set_checks": lp_checks,
                         "max_x_N_rel_err": float_stats(lp_err_rN), "min_x_S_rel_err": float_stats(lp_err_sets),
                         "ok": max(lp_err_rN + lp_err_sets) <= 1e-7},
        "source_equivalent_metric_tail_share_range": {"min_over_optimal_face": float_stats(se_lo),
                                                      "max_over_optimal_face": float_stats(se_hi),
                                                      "per_tree": [[a, b] for a, b in zip(se_lo, se_hi)]},
    }
    dump_json(exact, cfg.out("e03_loss_transform.exact.json"))
    dump_json(flt, cfg.out("e03_loss_transform.float.json"))
    dump_json({"experiment": "e03_loss_transform", "seconds": timer.seconds()}, cfg.out("timings/e03.json"))
    return exact, flt
