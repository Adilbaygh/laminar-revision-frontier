"""e01: exactness of (3.1), (3.2), (3.3), (3.4) and of the recovery, against each other (exact)
and against the independent LP, its dual and the LP domain end (float); Table 1 of the article."""
from __future__ import annotations

import random
from fractions import Fraction

from lrf import constructions as C
from lrf import frontier as F
from lrf import lp_reference as LP
from lrf import pwl
from lrf import recover as R
from lrf.store import dump_json

from .common import SEED_POINTS, Config, Timer, eval_points, float_stats, laminar_set, rel_err, summary_q

Q = Fraction


def _examples():
    out = {}
    ex1 = F.weighted_frontier(C.example_9_1())
    out["example_9_1"] = {
        "knots": pwl.to_strings(ex1.knots), "lmax": ex1.lmax,
        "knots_match_paper": ex1.knots == C.EXAMPLE_9_1_KNOTS,
        "inverse": {str(b): ex1.inverse(b) for b in C.EXAMPLE_9_1_INVERSE},
        "inverse_match_paper": all(ex1.inverse(b) == v for b, v in C.EXAMPLE_9_1_INVERSE.items()),
    }
    ex2 = F.weighted_frontier(C.example_9_2())
    out["example_9_2"] = {"knots": pwl.to_strings(ex2.knots), "lmax": ex2.lmax,
                          "knots_match_paper": ex2.knots == C.EXAMPLE_9_2_KNOTS}
    ch_inst = C.chain_counterexample()
    ch = F.weighted_frontier(ch_inst)
    out["chain"] = {"knots": pwl.to_strings(ch.knots), "lmax": ch.lmax, "M0": ch.value(0),
                    "interior_breakpoints": ch.interior_breakpoints, "n": ch_inst.n, "m": ch_inst.m,
                    "n_plus_m": ch_inst.n + ch_inst.m,
                    "breakpoints_match_review": tuple(ch.xs()[1:-1]) == C.CHAIN_BREAKPOINTS,
                    "lmax_match_review": ch.lmax == C.CHAIN_LMAX, "M0_match_review": ch.value(0) == C.CHAIN_M0,
                    "slopes": ch.slopes()}
    return out


def run(cfg: Config):
    timer = Timer()
    rng = random.Random(SEED_POINTS)
    insts = laminar_set(cfg)
    checks = {k: 0 for k in ("pwl_vs_point", "greedy_feasible", "greedy_cost_eq_M", "greedy_below_y",
                             "unit_formula_eq_weighted", "unit_recovery", "unit_frontier_eq_weighted",
                             "antichain_13_eq_Y_minus_F", "antichain_13_eq_14", "convex_nondecreasing",
                             "inverse_roundtrip")}
    fails = {k: 0 for k in checks}
    fail_ids = []
    knots, singleton = [], 0
    lp_err, dual_err, lmax_err, budget_err = [], [], [], []
    lp_viol = []
    for t, inst in enumerate(insts):
        front = F.weighted_frontier(inst)
        knots.append(front.interior_breakpoints)
        if front.lmax == 0:
            singleton += 1
        ok_inst = True

        def check(name, cond):
            nonlocal ok_inst
            checks[name] += 1
            if not cond:
                fails[name] += 1
                ok_inst = False

        check("convex_nondecreasing", pwl.is_convex(front.knots) and pwl.is_nondecreasing(front.knots))
        unit = len(set(inst.w)) == 1
        if unit:
            check("unit_frontier_eq_weighted", F.unit_frontier(inst).knots == front.knots)
        pts = eval_points(front, rng)
        for ell in pts:
            v = front.value(ell)
            check("pwl_vs_point", v == F.point_value(inst, ell))
            x = R.recover_greedy(inst, ell)
            check("greedy_feasible", R.max_violation(inst, ell, x) <= 0)
            check("greedy_cost_eq_M", R.objective(inst, x) == v)
            y = inst.y(ell)
            check("greedy_below_y", all(x[i] <= y[i] for i in range(inst.n)))
            # Theorem 3.1 quantities exist for every instance (S = all leaves)
            Fvals = F._F_root(inst, y)
            Yroot = sum(y)
            E, J = F.antichain_certificate(inst, ell)
            check("antichain_13_eq_Y_minus_F", E == Yroot - Fvals[-1])
            if sum(1 for nd in inst.nodes if nd.C is not None) <= 12:
                check("antichain_13_eq_14", E == F.antichain_bruteforce(inst, ell))
            if unit:
                check("unit_formula_eq_weighted", F.point_value_unit(inst, ell) == v)
                xu = R.recover_unit(inst, ell)
                check("unit_recovery", R.max_violation(inst, ell, xu) <= 0 and R.objective(inst, xu) == v)
        # inverse (3.4): Lambda(M(l)) >= l, and M(Lambda(B)) = B on the strictly increasing part
        M0, Mend = front.value(0), front.value(front.lmax)
        for B in (M0, (M0 + Mend) / 2, Mend, Mend + 1):
            lam = front.inverse(B)
            check("inverse_roundtrip", lam is not None and front.value(lam) <= B
                  and (lam == front.lmax or front.value(lam) == B))
        if M0 > 0:
            check("inverse_roundtrip", front.inverse(M0 - Q(1, 10**6)) is None)
        # float: LP, dual, domain, budget LP
        for ell in pts[:8]:
            res = LP.solve_repair(inst, ell)
            lp_err.append(rel_err(res["value"], front.value(ell)))
            lp_viol.append(res["max_violation"])
            if all(inst.U[i] <= inst.d[i] for i in range(inst.n)):
                dual_err.append(rel_err(LP.solve_dual(inst, ell)["value"], front.value(ell)))
        lmax_err.append(abs(LP.lmax_lp(inst) - float(front.lmax)))
        for B in (M0, (M0 + Mend) / 2, Mend + 1):
            budget_err.append(abs(LP.solve_budget(inst, B)["value"] - float(front.inverse(B))))
        if not ok_inst:
            fail_ids.append(t)
    exact = {
        "experiment": "e01_exactness", "quick": cfg.quick,
        "examples": _examples(),
        "random": {"instances": len(insts), "n_range": [min(i.n for i in insts), max(i.n for i in insts)],
                   "singleton_domains": singleton, "checks": checks, "failures": fails,
                   "failed_instances": fail_ids, "interior_breakpoints": summary_q([Q(k) for k in knots])},
    }
    flt = {
        "experiment": "e01_exactness", "quick": cfg.quick,
        "lp_vs_exact_rel": float_stats(lp_err), "lp_max_violation": float_stats(lp_viol),
        "dual_vs_exact_rel": float_stats(dual_err), "lmax_lp_vs_exact_abs": float_stats(lmax_err),
        "budget_lp_vs_inverse_abs": float_stats(budget_err),
        "acceptance": {"rel_tol": 1e-7, "lp_ok": max(lp_err) <= 1e-7, "dual_ok": max(dual_err) <= 1e-7,
                       "lmax_ok": max(lmax_err) <= 1e-9, "budget_ok": max(budget_err) <= 1e-7},
    }
    dump_json(exact, cfg.out("e01_exactness.exact.json"))
    dump_json(flt, cfg.out("e01_exactness.float.json"))
    dump_json({"experiment": "e01_exactness", "seconds": timer.seconds()}, cfg.out("timings/e01.json"))
    return exact, flt
