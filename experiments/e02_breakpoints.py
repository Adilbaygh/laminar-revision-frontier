"""e02: breakpoint counts against the upper bounds n + r m, n + sum_v r_v (Theorem 4.1) and
m + n(5 log2 n + 4) (Theorem 4.2), and the extremal families: star, chain (Example 4.1), doubling
family (Theorem 4.3) and scaled copies (Lemma 4.1). All results are exact (Section 7.3)."""
from __future__ import annotations

import math
from fractions import Fraction

from lrf import constructions as C
from lrf import frontier as F
from lrf.store import dump_json

from .common import Config, Timer, balanced_raws, shaped_set, summary_q

Q = Fraction


def _bound_row(inst, front):
    b = F.breakpoint_bounds(inst)
    K = front.interior_breakpoints
    b.update(K=K,
             within_n_plus_rm=K <= b["bound_n_plus_rm"],
             within_n_plus_sum_rv=K <= b["bound_n_plus_sum_rv"],
             within_review_log=K <= b["bound_review_log_floor"])
    return b


def run(cfg: Config):
    timer = Timer()
    out = {"experiment": "e02_breakpoints", "quick": cfg.quick}
    # ------------------------------------------------------------ random shapes
    rows = {}
    for inst in shaped_set(cfg):
        front = F.weighted_frontier(inst)
        b = _bound_row(inst, front)
        key = f"{inst.meta['shape']}|n={inst.n}|r={inst.meta['r'] if inst.meta['r'] else 'n'}"
        rows.setdefault(key, []).append(b)
    shaped = {}
    viol = {"n_plus_rm": 0, "n_plus_sum_rv": 0, "review_log": 0}
    for key in sorted(rows):
        rs = rows[key]
        for name in viol:
            viol[name] += sum(1 for r in rs if not r[f"within_{name}"])
        shaped[key] = {"instances": len(rs), "K": summary_q([Q(r["K"]) for r in rs]),
                       "max_K_over_n_plus_sum_rv": max(Q(r["K"], r["bound_n_plus_sum_rv"]) for r in rs),  # small ints
                       "max_K_over_n_plus_rm": max(Q(r["K"], r["bound_n_plus_rm"]) for r in rs)}
    per_instance = [{"group": key, "n": r["n"], "m": r["m"], "r": r["r"], "K": r["K"],
                     "bound_n_plus_sum_rv": r["bound_n_plus_sum_rv"], "bound_n_plus_rm": r["bound_n_plus_rm"]}
                    for key in sorted(rows) for r in rows[key]]
    out["random_shapes"] = {"groups": shaped, "violations": viol, "per_instance": per_instance,
                            "instances": sum(len(v) for v in rows.values())}
    # ------------------------------------------------------------ star family
    star = []
    for n in ((4, 6, 10, 20, 30) if cfg.quick else (4, 6, 10, 20, 30, 50, 80)):
        inst = C.star_family(n)
        front = F.weighted_frontier(inst)
        star.append({"n": n, "K": front.interior_breakpoints, "two_n_minus_2": 2 * n - 2,
                     "bound_n_plus_rm": n + n * 1, "attains_2n_minus_2": front.interior_breakpoints == 2 * n - 2})
    out["star"] = star
    # ------------------------------------------------------------ chain certificate
    ch_inst = C.chain_counterexample()
    ch = F.weighted_frontier(ch_inst)
    out["chain"] = dict(_bound_row(ch_inst, ch), n_plus_m=ch_inst.n + ch_inst.m,
                        exceeds_n_plus_m=ch.interior_breakpoints > ch_inst.n + ch_inst.m)
    # ------------------------------------------------------------ doubling family (Theorem 4.3)
    bal = []
    raws = balanced_raws(cfg)
    by_q = {}
    for raw in raws:
        rec = C.balanced_record(raw)
        inst = C.balanced_instance(raw)
        front = F.weighted_frontier(inst)
        n = inst.n
        prot = sum(1 for x in front.xs()[1:-1] if x <= Q(1, 2))
        lower = n * int(math.log2(n)) // 2
        row = _bound_row(inst, front)
        row.update(protected=prot, lower_bound_n_half_log2_n=lower, attains_lower=prot >= lower,
                   construction_knots=rec["knots"], construction_protected=rec["protected"],
                   frontier_equals_construction=set(front.xs()[1:-1]) == set(rec["knot_list"]),
                   lmax=front.lmax, endpoint_gt_147_200=front.lmax > Q(147, 200),
                   min_knot_above_half=min((x for x in front.xs()[1:-1] if x > Q(1, 2)), default=None),
                   delta=raw.get("delta"), eps=raw.get("eps"))
        bal.append(row)
        by_q[n] = raw
    out["balanced"] = bal
    # ------------------------------------------------------------ r-copies (perfect binary, r = q weights)
    # Proposition 4.1 (dependence on the number r of distinct weights), separate from the Theta(n log n)
    # family above. The range goes well past 32 copies, where an earlier scale rule failed.
    rc = []
    combos = [(4, 4), (8, 2), (4, 8), (8, 4), (16, 2), (4, 64)] if cfg.quick else \
        [(q, c) for q in (4, 8, 16, 32) for c in (1, 2, 4, 8, 16, 32, 64, 128, 256)
         if 16 <= q * c <= 4096]
    for q, c in combos:
        if q not in by_q:
            continue
        inst = C.r_copies_family(by_q[q], c)
        front = F.weighted_frontier(inst)
        n = inst.n
        knots = front.xs()[1:-1]
        prot = sum(1 for x in knots if x <= Q(1, 2))
        lower = n * int(math.log2(q)) // 2
        upper = n * (int(math.log2(q)) + 2)
        # independent check of Lemma 4.1: knots of the joined frontier = union of the scaled base knots
        # inside the common domain, the scaled sets being pairwise disjoint
        base_knots = F.weighted_frontier(C.balanced_instance(by_q[q])).xs()[1:-1]
        scales = [Q(v) for v in inst.meta["scales"]]
        scaled = [{x / s for x in base_knots} for s in scales]
        union = set().union(*scaled)
        row = _bound_row(inst, front)
        row.update(q=q, copies=c, r=len(set(inst.w)), protected=prot, lower_bound_n_half_log2_r=lower,
                   upper_bound_n_log2r_plus_2=upper, attains_lower=prot >= lower,
                   protected_equals_lower=prot == lower, within_upper=front.interior_breakpoints <= upper,
                   lmax=front.lmax, scale_max=max(scales), domain_endpoint_gt_half=front.lmax > Q(1, 2),
                   scaled_knot_sets_disjoint=len(union) == sum(len(v) for v in scaled),
                   frontier_equals_scaled_union=set(knots) == {x for x in union if x < front.lmax})
        rc.append(row)
    out["r_copies"] = rc
    out["all_bounds_hold"] = (all(v == 0 for v in viol.values()) and all(r["within_n_plus_sum_rv"] and r["within_review_log"] for r in bal)
                              and all(r["within_upper"] for r in rc))
    out["all_families_attain"] = (all(s["attains_2n_minus_2"] for s in star) and out["chain"]["exceeds_n_plus_m"]
                                  and all(r["attains_lower"] for r in bal)
                                  and all(r["attains_lower"] and r["domain_endpoint_gt_half"] and r["scaled_knot_sets_disjoint"]
                                          and r["frontier_equals_scaled_union"] for r in rc))
    dump_json(out, cfg.out("e02_breakpoints.exact.json"))
    dump_json({"experiment": "e02_breakpoints", "seconds": timer.seconds()}, cfg.out("timings/e02.json"))
    return out
