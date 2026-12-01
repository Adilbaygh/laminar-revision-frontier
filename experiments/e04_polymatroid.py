"""e04 (supplementary, not reported in the article): the formula (3.3) with the network residual rank (multi-terminal, lossless network,
user-level metric) against a direct LP. H(S) is exact (Fraction max flow); the LP is float."""
from __future__ import annotations

import random
from fractions import Fraction

from lrf import polymatroid as P
from lrf.store import dump_json

from .common import SEED_POINTS, Config, Timer, float_stats, network_set, rel_err

Q = Fraction


def run(cfg: Config):
    timer = Timer()
    rng = random.Random(SEED_POINTS + 4)
    nets = network_set(cfg)
    errs, npoints, monotone_fail, submod_checks, submod_fail = [], 0, 0, 0, 0
    for net in nets:
        for ell in P.rational_targets(net, rng):
            val, Hs = P.formula_value(net, ell)
            npoints += 1
            if any(b < a for a, b in zip(Hs[:-1], Hs[1:])):     # nested prefixes: H nondecreasing
                monotone_fail += 1
            lpv = P.direct_lp(net, ell)
            errs.append(rel_err(lpv, val))
        # submodularity spot check of the residual rank at l = 0 on random pairs of sets
        L = [Q(0)] * net.F
        y = [min(net.U[f], net.p[f]) for f in range(net.F)]

        def H(S):
            return P.max_flow(net, [y[f] if f in S else L[f] for f in range(net.F)])
        for _ in range(3):
            A = {f for f in range(net.F) if rng.randint(0, 1)}
            B = {f for f in range(net.F) if rng.randint(0, 1)}
            submod_checks += 1
            if H(A) + H(B) < H(A | B) + H(A & B):
                submod_fail += 1
    exact = {"experiment": "e04_polymatroid", "quick": cfg.quick, "networks": len(nets),
             "points": npoints, "prefix_rank_monotonicity_failures": monotone_fail,
             "submodularity_checks": submod_checks, "submodularity_failures": submod_fail}
    flt = {"experiment": "e04_polymatroid", "quick": cfg.quick, "formula_vs_direct_lp_rel": float_stats(errs),
           "acceptance": {"rel_tol": 1e-7, "lp_ok": max(errs) <= 1e-7}}
    dump_json(exact, cfg.out("e04_polymatroid.exact.json"))
    dump_json(flt, cfg.out("e04_polymatroid.float.json"))
    dump_json({"experiment": "e04_polymatroid", "seconds": timer.seconds()}, cfg.out("timings/e04.json"))
    return exact, flt
