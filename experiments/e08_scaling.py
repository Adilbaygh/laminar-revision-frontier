"""e08: size of the exact frontier and wall time against n, r and the tree shape.

Counts (K, sum_v r_v, node recomputations, curve sizes) are exact and deterministic; times go
to results/timings only. A single LP point query is timed for orientation; it is not compared
with the complete frontier (different outputs). Instances are regenerated from SEED_SCALING.
"""
from __future__ import annotations

import random
import statistics
import time

from lrf import frontier as F
from lrf import generators as G
from lrf import lp_reference as LP
from lrf.store import dump_json

from .common import SEED_SCALING, Config, Timer


def _configs(quick):
    out = []
    if quick:
        for shape in ("binary", "star", "random"):
            for n in (100, 1000):
                for r in (1, 5, 20):
                    out.append((shape, n, r))
        for r in (1, 5, 20, None):
            out.append(("chain", 100, r))
        return out
    for shape in ("binary", "star", "random"):
        for n in (100, 1000, 10000):
            for r in (1, 5, 20, None):
                if n == 10000 and r is None:
                    continue                      # O(n^2 log n) curve work; outside the time budget
                out.append((shape, n, r))
    for n in (100, 1000):
        for r in (1, 5, 20, None):
            out.append(("chain", n, r))           # chain LP rows are dense (n^2/2 nonzeros): n <= 1000
    return out


def _timed(fn, budget_s=2.0, max_rep=5):
    times, value = [], None
    while len(times) < max_rep and (not times or sum(times) < budget_s):
        t0 = time.perf_counter()
        value = fn()
        times.append(time.perf_counter() - t0)
    return value, {"repeats": len(times), "median_s": statistics.median(times), "min_s": min(times),
                   "max_s": max(times)}


def run(cfg: Config):
    timer = Timer()
    rng = random.Random(SEED_SCALING)
    exact_rows, time_rows = [], []
    for shape, n, r in _configs(cfg.quick):
        inst = G.shaped(rng, shape, n, r)
        front, tf = _timed(lambda: F.weighted_frontier(inst))
        b = F.breakpoint_bounds(inst)
        ell = front.lmax / 2
        lp, tl = _timed(lambda: LP.solve_repair(inst, ell))
        key = {"shape": shape, "n": n, "r_param": r if r else "n"}
        exact_rows.append(dict(key, K=front.interior_breakpoints, m=inst.m, r=b["r"], depth=inst.depth(),
                               sum_rv=b["sum_rv"], node_recomputations=front.stats["node_recomputations"],
                               max_node_curve=front.stats["max_node_curve"],
                               bound_n_plus_sum_rv=b["bound_n_plus_sum_rv"],
                               bound_review_log_floor=b["bound_review_log_floor"],
                               within_bounds=front.interior_breakpoints <= min(b["bound_n_plus_sum_rv"],
                                                                               b["bound_review_log_floor"]),
                               recomputations_equal_sum_rv=front.stats["node_recomputations"] == b["sum_rv"]))
        time_rows.append(dict(key, frontier=tf, lp_point_query=tl,
                              lp_point_rel_err=abs(lp["value"] - float(front.value(ell))) /
                              max(1.0, abs(float(front.value(ell))))))
    exact = {"experiment": "e08_scaling", "quick": cfg.quick, "seed": SEED_SCALING, "rows": exact_rows,
             "all_within_bounds": all(r["within_bounds"] for r in exact_rows),
             "all_recomputations_equal_sum_rv": all(r["recomputations_equal_sum_rv"] for r in exact_rows)}
    dump_json(exact, cfg.out("e08_scaling.exact.json"))
    dump_json({"experiment": "e08_scaling", "seconds": timer.seconds(), "rows": time_rows,
               "protocol": "median of up to 5 repeats or until 2 s accumulated; single process"},
              cfg.out("timings/e08_scaling.json"))
    return exact
