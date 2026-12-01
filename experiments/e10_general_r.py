"""e10: arbitrary numbers r of distinct weights on perfect binary trees (extension of Proposition 4.1).

Part A  weight-shift identity M_{w+c} = M_w + c M_1 on the random rational instances of e01, with M_1
        from the equal-weight recursion of Theorem 3.1 and the other two frontiers from Theorem 3.2;
        the breakpoints of M_{w+c} are the union of those of M_w and M_1.
Part B  shifted scaled copies (lrf.constructions.general_r_family) for r that is not a power of two:
        exactly r distinct weights, common domain endpoint above 1/2, the same knots as the unshifted
        family, a constant difference equal to k times the equal-weight frontier of the shifted copy,
        the joined frontier equal to the sum of the stand-alone copy frontiers, at least
        (n/2) floor(log2 r) breakpoints in (0, 1/2], and K <= n + sum_v r_v <= the perfect-binary bound.
Part C  random instances with binding capacities on perfect binary trees, r not a power of two:
        K <= n + sum_v r_v <= n + n t + n r / 2^t - r, t = floor(log2 r).
Part D  r = 1: equal weights, d = U = 1, distinct p_i in (0, 1) and non-binding capacities on a perfect
        binary tree give M_1 = sum_i max(0, l - p_i) with exactly n breakpoints.

Hypotheses H19-H21 (written before the first run). All results are exact.
"""
from __future__ import annotations

import random
from fractions import Fraction

from lrf import constructions as C
from lrf import frontier as F
from lrf import generators as G
from lrf.laminar import LaminarInstance, Node
from lrf.store import dump_json

from .common import Config, Timer, balanced_raws, laminar_set

Q = Fraction
SEED_E10 = 1010
SHIFTS = (Q(1), Q(5, 2), Q(7))                         # Part A: shift of instance t is SHIFTS[t % 3]
GRID_FULL = {16: (3, 5, 6, 7, 12, 13, 15),
             64: (3, 5, 6, 7, 12, 13, 24, 48, 63),
             256: (3, 5, 7, 12, 24, 48, 100, 192, 255),
             1024: (3, 7, 12, 48, 100, 384, 768, 1023)}
GRID_QUICK = {16: (3, 5, 6, 7, 12, 13, 15), 32: (3, 24, 31)}
PART_C_FULL = ((8, 16, 32, 64), (3, 5, 6, 7, 12), 10)   # n values, r values (r < n), repetitions
PART_C_QUICK = ((8, 16), (3, 5, 6, 7, 12), 3)


def _log2_floor(r):
    return r.bit_length() - 1


def _unit(inst):
    return LaminarInstance(inst.d, inst.U, inst.p, [1] * inst.n, inst.nodes, name=f"{inst.name}|w=1")


def _shifted(inst, c):
    return LaminarInstance(inst.d, inst.U, inst.p, [v + c for v in inst.w], inst.nodes,
                           name=f"{inst.name}+{c}", meta=dict(inst.meta, shift=str(c)))


def part_a(cfg: Config):
    insts = laminar_set(cfg)
    points = identity_fail = union_fail = lmax_fail = positive = 0
    for t, inst in enumerate(insts):
        c = SHIFTS[t % len(SHIFTS)]
        fw = F.weighted_frontier(inst)
        fc = F.weighted_frontier(_shifted(inst, c))
        f1 = F.unit_frontier(_unit(inst))
        if not (fw.lmax == fc.lmax == f1.lmax):
            lmax_fail += 1
            continue
        if fw.lmax > 0:
            positive += 1
        xs = sorted(set(fw.xs()) | set(fc.xs()) | set(f1.xs()))
        for x in xs:
            points += 1
            if fc.value(x) != fw.value(x) + c * f1.value(x):
                identity_fail += 1
        if set(fc.xs()[1:-1]) != set(fw.xs()[1:-1]) | set(f1.xs()[1:-1]):
            union_fail += 1
    return {"instances": len(insts), "positive_domain": positive, "shifts": [str(s) for s in SHIFTS],
            "points_checked": points, "identity_failures": identity_fail,
            "breakpoint_union_failures": union_fail, "domain_failures": lmax_fail,
            "all_hold": identity_fail == 0 and union_fail == 0 and lmax_fail == 0}


def part_b(cfg: Config, by_q):
    """Rows of the exact results and the seconds per combination (kept out of the exact file)."""
    grid = GRID_QUICK if cfg.quick else GRID_FULL
    rows, secs = [], {}
    for n in sorted(grid):
        for r in grid[n]:
            t = _log2_floor(r)
            q = 1 << t
            if r > n or q == r or q not in by_q:
                continue
            timer = Timer()
            copies, k = n // q, r - q
            raw = by_q[q]
            inst = C.general_r_family(raw, copies, k)
            plain = C.r_copies_family(raw, copies)
            fg, fu = F.weighted_frontier(inst), F.weighted_frontier(plain)
            knots = fg.xs()[1:-1]
            protected = sum(1 for x in knots if x <= Q(1, 2))
            lower = (n // 2) * t
            bounds = F.breakpoint_bounds(inst)
            pb = n + C.perfect_binary_sum_rv_bound(n, r)
            closed = n + n * t + n * r // q - r
            # stand-alone copies: separation of the joined frontier and the shifted copy
            scales = [Q(v) for v in inst.meta["scales"]]
            copy_fronts = [F.weighted_frontier(C.copy_instance(raw, s, k if c == copies - 1 else 0))
                           for c, s in enumerate(scales)]
            m1_shifted = F.unit_frontier(_unit(C.copy_instance(raw, scales[-1], 0)))
            union = set()
            for cf in copy_fronts:
                union |= {x for x in cf.xs()[1:-1] if x < fg.lmax}
            same_points = sorted(set(fg.xs()) | set(fu.xs()))
            diffs = {fg.value(x) - fu.value(x) for x in same_points}
            const_shift = k * m1_shifted.value(0)
            sep_ok = all(fg.value(x) == sum(cf.value(x) for cf in copy_fronts) for x in fg.xs())
            m1_const = len({m1_shifted.value(x) for x in m1_shifted.xs()}) == 1
            row = {
                "n": n, "r": r, "t": t, "q": q, "copies": copies, "shift": k,
                "distinct_weights": len(set(inst.w)), "K": fg.interior_breakpoints, "protected": protected,
                "lower_n_half_floor_log2_r": lower, "attains_lower": protected >= lower,
                "protected_equals_lower": protected == lower, "lmax": fg.lmax,
                "domain_endpoint_gt_half": fg.lmax > Q(1, 2),
                "same_knots_as_unshifted": fg.xs() == fu.xs() and fg.lmax == fu.lmax,
                "difference_constant": len(diffs) == 1, "difference": next(iter(diffs)) if len(diffs) == 1 else None,
                "difference_equals_k_times_M1": diffs == {const_shift}, "M1_shifted_copy_constant": m1_const,
                "joined_equals_sum_of_copies": sep_ok, "knots_equal_union_of_copies": set(knots) == union,
                "sum_rv": bounds["sum_rv"], "bound_n_plus_sum_rv": bounds["bound_n_plus_sum_rv"],
                "bound_perfect_binary": pb, "bound_closed_form": closed, "bound_n_t_plus_3": n * (t + 3),
                "within_bounds": (fg.interior_breakpoints <= bounds["bound_n_plus_sum_rv"] <= pb == closed
                                  <= n * (t + 3)),
            }
            secs[f"n={n}|r={r}"] = timer.seconds()
            row["all_claims"] = (row["distinct_weights"] == r and row["attains_lower"] and row["domain_endpoint_gt_half"]
                                 and row["same_knots_as_unshifted"] and row["difference_equals_k_times_M1"]
                                 and row["M1_shifted_copy_constant"] and row["joined_equals_sum_of_copies"]
                                 and row["knots_equal_union_of_copies"])
            rows.append(row)
            print(f"  e10 B: n={n:5d} r={r:5d} q={q:4d} copies={copies:4d} K={row['K']:6d} "
                  f"protected={protected:6d} lower={lower:6d} ok={row['all_claims'] and row['within_bounds']} "
                  f"({secs[f'n={n}|r={r}']:.1f} s)", flush=True)
    return rows, secs


def part_c(cfg: Config):
    ns, rs, reps = PART_C_QUICK if cfg.quick else PART_C_FULL
    rng = random.Random(SEED_E10)
    rows = []
    for n in ns:
        for r in rs:
            if r >= n:
                continue
            t = _log2_floor(r)
            for _ in range(reps):
                inst = G.shaped(rng, "binary", n, r)
                fr = F.weighted_frontier(inst)
                b = F.breakpoint_bounds(inst)
                pb = n + C.perfect_binary_sum_rv_bound(n, r)
                rows.append({"n": n, "r": r, "distinct_weights": len(set(inst.w)), "K": fr.interior_breakpoints,
                             "sum_rv": b["sum_rv"], "bound_n_plus_sum_rv": b["bound_n_plus_sum_rv"],
                             "bound_perfect_binary": pb,
                             "within": fr.interior_breakpoints <= b["bound_n_plus_sum_rv"] <= pb <= n * (t + 3)})
    return {"seed": SEED_E10, "instances": len(rows), "violations": sum(1 for x in rows if not x["within"]),
            "wrong_r": sum(1 for x in rows if x["distinct_weights"] != x["r"]),
            "max_K_over_bound_perfect_binary": max((Q(x["K"], x["bound_perfect_binary"]) for x in rows), default=None),
            "per_instance": rows}


def part_d(cfg: Config):
    rows = []
    for n in sorted(GRID_QUICK if cfg.quick else GRID_FULL):
        tree = G.shape_tree("binary", n)
        nodes = [Node(ch, idx, Q(len(idx))) for ch, idx in tree]       # C_v = sum of U below: never binding
        inst = LaminarInstance([1] * n, [1] * n, [Q(i + 1, n + 1) for i in range(n)], [1] * n, nodes,
                               name=f"equal_weights_{n}")
        fr = F.weighted_frontier(inst)
        rows.append({"n": n, "lmax": fr.lmax, "K": fr.interior_breakpoints,
                     "knots_equal_p": set(fr.xs()[1:-1]) == set(inst.p), "attains_n": fr.interior_breakpoints == n})
    return rows


def run(cfg: Config):
    timer = Timer()
    out = {"experiment": "e10_general_r", "quick": cfg.quick}
    out["weight_shift_identity"] = part_a(cfg)
    print(f"  e10 A: {out['weight_shift_identity']['instances']} instances, "
          f"{out['weight_shift_identity']['points_checked']} points, all hold: "
          f"{out['weight_shift_identity']['all_hold']}", flush=True)
    by_q = {len(raw["d"]): raw for raw in balanced_raws(cfg)}
    out["general_r_family"], secs = part_b(cfg, by_q)
    out["random_perfect_binary"] = part_c(cfg)
    out["equal_weights_r1"] = part_d(cfg)
    rb, rc = out["general_r_family"], out["random_perfect_binary"]
    out["H19_weight_shift_identity"] = out["weight_shift_identity"]["all_hold"]
    out["H20_lower_bound_any_r"] = (bool(rb) and all(x["all_claims"] for x in rb)
                                    and all(x["attains_n"] and x["knots_equal_p"] for x in out["equal_weights_r1"]))
    out["H21_upper_bound_any_r"] = (all(x["within_bounds"] for x in rb) and rc["violations"] == 0
                                    and rc["wrong_r"] == 0)
    dump_json(out, cfg.out("e10_general_r.exact.json"))
    dump_json({"experiment": "e10_general_r", "seconds": timer.seconds(),
               "part_b_seconds": secs},
              cfg.out("timings/e10.json"))
    return out
