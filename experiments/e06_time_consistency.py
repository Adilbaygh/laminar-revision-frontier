"""e06: information-free rolling horizon (truth = forecast, exact execution); Proposition 6.1.

Each hierarchy restarts every period from its own initial plan: MM (global floor first) and PL
(period-floor leximin first). RH-LR (safe rule of Section 6, no budget limit) starts from the MM plan.
A revision without new information is a time inconsistency. LP-based, float results.
"""
from __future__ import annotations

import numpy as np

from lrf import rolling as RH
from lrf.store import dump_json

from .common import Config, Timer, float_stats, rh_infofree_set

THRESHOLD = 1e-5


def worked_example():
    from fractions import Fraction as Q
    d = [[Q(10)] * 2 for _ in range(2)]
    ex = {"m": 2, "n": 2, "branches": [[0], [1]], "d": d, "Cb": [[Q(1000)] * 2 for _ in range(2)],
          "W": [Q(2), Q(12)], "Q": None}
    out = {}
    for kind in ("MM", "PL"):
        p0 = RH.initial_plan(ex, kind)
        res = RH.run_policy(ex, ex, None, kind, plan0=p0)
        out[kind] = {"initial_plan": p0.round(9).tolist(), "revisions": res["revisions"].round(9).tolist()}
    p0 = RH.initial_plan(ex, "MM")
    res = RH.run_policy(ex, ex, None, "RH-LR", plan0=p0, lam_ref=RH.plan_floor(p0, RH.floatify(ex)["d"]))
    out["RH-LR_from_MM_plan"] = {"revisions": res["revisions"].round(9).tolist(), "targets": res["targets"]}
    return out


def run(cfg: Config):
    timer = Timer()
    seasons = rh_infofree_set(cfg)
    rows = []
    for data in seasons:
        F = RH.floatify(data)
        plan_mm = RH.initial_plan(data, "MM")
        plan_pl = RH.initial_plan(data, "PL")
        row = {}
        for pol, p0 in (("MM", plan_mm), ("PL", plan_pl), ("RH-LR", plan_mm)):
            res = RH.run_policy(data, data, None, pol, plan0=p0, lam_ref=RH.plan_floor(p0, F["d"]))
            rel = float(res["revisions"].sum() / p0.sum())
            row[pol] = {"relative_revision": rel, "floor": RH.realized_floor(res["hx"], data["d"]),
                        "volume": float(res["hx"].sum()), "retries": res["log"]["retries"]}
        rows.append(row)
    summary = {}
    for pol in ("MM", "PL", "RH-LR"):
        rel = [r[pol]["relative_revision"] for r in rows]
        summary[pol] = {"seasons_with_revision": int(sum(v > THRESHOLD for v in rel)),
                        "relative_revision": float_stats(rel),
                        "realized_floor": float_stats([r[pol]["floor"] for r in rows]),
                        "realized_volume": float_stats([r[pol]["volume"] for r in rows]),
                        "lp_retries": int(sum(r[pol]["retries"] for r in rows))}
    n = len(rows)
    out = {"experiment": "e06_time_consistency", "quick": cfg.quick, "seasons": n,
           "threshold_relative": THRESHOLD, "summary": summary,
           "floor_PL_minus_MM": float_stats([r["PL"]["floor"] - r["MM"]["floor"] for r in rows]),
           "volume_rel_MM_minus_PL": float_stats([(r["MM"]["volume"] - r["PL"]["volume"]) / r["MM"]["volume"]
                                                  for r in rows]),
           "worked_example": worked_example(),
           "H11": {"PL_zero": summary["PL"]["seasons_with_revision"] == 0,
                   "RHLR_zero": summary["RH-LR"]["seasons_with_revision"] == 0,
                   "MM_at_least_half": summary["MM"]["seasons_with_revision"] >= n / 2},
           "per_season": rows}
    dump_json(out, cfg.out("e06_time_consistency.float.json"))
    dump_json({"experiment": "e06_time_consistency", "seconds": timer.seconds()}, cfg.out("timings/e06.json"))
    return out
