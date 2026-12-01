"""Shared configuration, data sets and small statistics helpers for the experiments."""
from __future__ import annotations

import math
import random
import statistics
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from lrf import constructions as C
from lrf import generators as G
from lrf import polymatroid as P
from lrf import transform as T
from lrf.laminar import LaminarInstance
from lrf.store import dump_json, load_json

Q = Fraction

# Seeds (fixed and published).
SEED_LAMINAR = 301126
SEED_LOSSY_V2 = 301127
SEED_SHAPED = 301128
SEED_LOSSY_IRR = 303
SEED_NETWORK = 33
SEED_RH_INFOFREE = 2026
SEED_RH_SHOCKS = 7070
SEED_SCALING = 404
SEED_POINTS = 515                     # random rational evaluation points

SIZES = {                             # (full, quick)
    "laminar": (1200, 120),
    "lossy_v2": (240, 60),
    "lossy_irr": (200, 40),
    "networks": (120, 30),
    "rh_infofree": (50, 8),
    "rh_shocks": (40, 8),
    "balanced_max_n": (512, 32),
}


@dataclass
class Config:
    root: Path
    quick: bool = False

    @property
    def data(self):
        return self.root / "DATA"

    @property
    def results(self):
        return self.root / ("results_quick" if self.quick else "results")

    def size(self, key):
        full, quick = SIZES[key]
        return quick if self.quick else full

    def out(self, name):
        return self.results / name


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def seconds(self):
        return round(time.perf_counter() - self.t0, 3)


def float_stats(values):
    vals = [float(v) for v in values]
    if not vals:
        return {"count": 0}
    return {"count": len(vals), "max": max(vals), "min": min(vals), "mean": statistics.fmean(vals),
            "median": statistics.median(vals)}


def rel_err(a, b):
    return abs(float(a) - float(b)) / max(1.0, abs(float(b)))


def qval(x, max_bits=256):
    """Exact Fraction when it is small enough to print, else its correctly rounded float
    (both are platform independent)."""
    x = Q(x)
    if x.numerator.bit_length() <= max_bits and x.denominator.bit_length() <= max_bits:
        return x
    return float(x)


def summary_q(values):
    """Summary of exact values. The mean is exact for integer data; otherwise only mean_float,
    an exactly rounded float (math.fsum of correctly rounded terms), is reported, because the
    exact mean of many rationals has an enormous denominator."""
    vals = sorted(Q(v) for v in values)
    if not vals:
        return {"count": 0}
    k = len(vals)
    med = vals[k // 2] if k % 2 else (vals[k // 2 - 1] + vals[k // 2]) / 2
    out = {"count": k, "min": qval(vals[0]), "max": qval(vals[-1]), "median": qval(med),
           "mean_float": math.fsum(float(v) for v in vals) / k}
    if all(v.denominator == 1 for v in vals):
        out["mean"] = sum(vals, Q(0)) / k
    return out


# ---------------------------------------------------------------------- data sets
def _cached(path: Path, build):
    if path.exists():
        return load_json(path)
    obj = build()
    dump_json(obj, path)
    return obj


def laminar_set(cfg: Config):
    """1200 rational laminar instances (generator v2_rational), n = 1 + t mod 30."""
    def build():
        rng = random.Random(SEED_LAMINAR)
        return {"seed": SEED_LAMINAR, "generator": "lrf.generators.v2_rational",
                "instances": [G.v2_rational(rng, 1 + t % 30, t).to_json() for t in range(SIZES["laminar"][0])]}
    obj = _cached(cfg.data / "e01_rational_laminar.json", build)
    insts = [LaminarInstance.from_json(o) for o in obj["instances"]]
    return insts[:cfg.size("laminar")]


SHAPES = ("random", "binary", "star", "chain")
SHAPE_N = (4, 8, 16, 32)
SHAPE_R = (1, 3, None)
SHAPE_REPS = 10


def shaped_set(cfg: Config):
    def build():
        rng = random.Random(SEED_SHAPED)
        out = []
        for shape in SHAPES:
            for n in SHAPE_N:
                for r in SHAPE_R:
                    for rep in range(SHAPE_REPS):
                        out.append(G.shaped(rng, shape, n, r).to_json())
        return {"seed": SEED_SHAPED, "generator": "lrf.generators.shaped", "instances": out}
    obj = _cached(cfg.data / "e02_shaped.json", build)
    insts = [LaminarInstance.from_json(o) for o in obj["instances"]]
    if cfg.quick:
        insts = [x for x in insts if x.n <= 16][::3]
    return insts


def balanced_raws(cfg: Config):
    """Balanced doubling family n = 2, 4, ..., max_n (each file built from the previous one)."""
    nmax = cfg.size("balanced_max_n")
    fam_dir = cfg.data / "families"
    raws, raw, n = [], None, 2
    while n <= nmax:
        path = fam_dir / f"balanced_{n}.json"
        if path.exists():
            raw = C.raw_from_json(load_json(path))
        else:
            raw = C.balanced_start() if raw is None else C.balanced_double(raw)[0]
            dump_json(C.raw_to_json(raw), path)
        raws.append(raw)
        n *= 2
    return raws


def lossy_sets(cfg: Config):
    def build_v2():
        rng = random.Random(SEED_LOSSY_V2)
        return {"seed": SEED_LOSSY_V2, "generator": "lrf.transform.lossy_tree_v2",
                "trees": [T.lossy_tree_v2(rng).to_json() for _ in range(SIZES["lossy_v2"][0])]}

    def build_irr():
        rng = random.Random(SEED_LOSSY_IRR)
        return {"seed": SEED_LOSSY_IRR, "generator": "lrf.transform.lossy_tree_irrigation",
                "trees": [T.lossy_tree_irrigation(rng).to_json() for _ in range(SIZES["lossy_irr"][0])]}
    a = _cached(cfg.data / "e03_lossy_v2.json", build_v2)
    b = _cached(cfg.data / "e03_lossy_irrigation.json", build_irr)
    return ([T.LossyTree.from_json(o) for o in a["trees"]][:cfg.size("lossy_v2")],
            [T.LossyTree.from_json(o) for o in b["trees"]][:cfg.size("lossy_irr")])


def network_set(cfg: Config):
    def build():
        rng = random.Random(SEED_NETWORK)
        return {"seed": SEED_NETWORK, "generator": "lrf.polymatroid.network_instance",
                "networks": [P.network_instance(rng).to_json() for _ in range(SIZES["networks"][0])]}
    obj = _cached(cfg.data / "e04_networks.json", build)
    return [P.Network.from_json(o) for o in obj["networks"]][:cfg.size("networks")]


def rh_infofree_set(cfg: Config):
    def build():
        rng = random.Random(SEED_RH_INFOFREE)
        return {"seed": SEED_RH_INFOFREE, "generator": "lrf.generators.rh_instance(m=6, n=6, nb=2)",
                "seasons": [G.rh_to_json(G.rh_instance(rng, 6, 6, 2)) for _ in range(SIZES["rh_infofree"][0])]}
    obj = _cached(cfg.data / "e06_rh_infofree.json", build)
    return [G.rh_from_json(o) for o in obj["seasons"]][:cfg.size("rh_infofree")]


def rh_shock_set(cfg: Config):
    def build():
        rng = random.Random(SEED_RH_SHOCKS)
        out = []
        for _ in range(SIZES["rh_shocks"][0]):
            nom = G.rh_instance(rng, 6, 8, 2)
            sh = G.rh_shock(rng, nom)
            out.append({"nominal": G.rh_to_json(nom),
                        "shock": {k: (str(v) if isinstance(v, Fraction) else v) for k, v in sh.items()}})
        return {"seed": SEED_RH_SHOCKS, "generator": "lrf.generators.rh_instance(m=6, n=8, nb=2) + rh_shock",
                "seasons": out}
    obj = _cached(cfg.data / "e07_rh_shocks.json", build)
    seasons = []
    for o in obj["seasons"][:cfg.size("rh_shocks")]:
        sh = dict(o["shock"])
        if "factor" in sh:
            sh["factor"] = Q(sh["factor"])
        seasons.append((G.rh_from_json(o["nominal"]), sh))
    return seasons


def eval_points(frontier, rng):
    """All knots, all segment midpoints and three random rationals in the domain."""
    xs = frontier.xs()
    pts = list(xs) + [(a + b) / 2 for a, b in zip(xs[:-1], xs[1:])]
    lm = frontier.lmax
    for _ in range(3):
        pts.append(lm * Q(rng.randint(0, 1000), 1000))
    return sorted(set(pts))


def log2_floor(x):
    return int(math.floor(math.log2(x)))
