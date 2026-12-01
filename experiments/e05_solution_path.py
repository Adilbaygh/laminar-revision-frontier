"""e05: Proposition 3.1, the interpolation of optimal plans at consecutive knots is exactly optimal (exact)."""
from __future__ import annotations

import random

from lrf import frontier as F
from lrf import recover as R
from lrf.store import dump_json

from .common import SEED_POINTS, Config, Timer, laminar_set

def run(cfg: Config):
    timer = Timer()
    rng = random.Random(SEED_POINTS + 5)
    checks = fails = used = 0
    segments = 0
    for inst in laminar_set(cfg):
        front = F.weighted_frontier(inst)
        if front.lmax == 0:
            continue
        used += 1
        segments += len(front.knots) - 1
        c, f = R.path_checks(inst, front, rng)
        checks += c
        fails += f
    out = {"experiment": "e05_solution_path", "quick": cfg.quick, "instances_with_positive_domain": used,
           "segments": segments, "interpolated_points": checks, "failures": fails,
           "statement": "x(theta) = (1-theta) x_a + theta x_b with greedy optima at consecutive knots is "
                        "feasible and D(x(theta)) = M(l(theta)) exactly"}
    dump_json(out, cfg.out("e05_solution_path.exact.json"))
    dump_json({"experiment": "e05_solution_path", "seconds": timer.seconds()}, cfg.out("timings/e05.json"))
    return out
