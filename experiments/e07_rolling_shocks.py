"""e07: rolling horizon with one persistent shock per season (revealed at period s).

Preliminary study, not reported in the article. Policies: B0 static repair, B1 RH-free (PL), B1-MM (ablation), B2 MM under the
external budget, RH-LR (safe rule of Section 6) and the Oracle (true data known in advance). All policies
start from the same PL plan of the nominal data. Budget per update: 10% of the initial plan
volume. LP-based, float results; paired by season.
"""
from __future__ import annotations

import statistics

import numpy as np

from lrf import generators as G
from lrf import rolling as RH
from lrf.store import dump_json

from .common import Config, Timer, float_stats, rh_shock_set

POLICIES = ("B0", "B1", "B1-MM", "B2", "RH-LR")
BUDGET_FRAC = 0.10
THRESHOLD = 1e-5


def run(cfg: Config):
    timer = Timer()
    rows = []
    for nominal, shock in rh_shock_set(cfg):
        true = G.apply_shock(nominal, shock)
        s = shock["s"]
        Fn = RH.floatify(nominal)
        p0 = RH.initial_plan(nominal, "PL")
        lam_ref = RH.plan_floor(p0, Fn["d"])
        vol0 = float(p0.sum())
        oracle = RH.initial_plan(true, "PL")
        row = {"shock": {"s": s, "kind": shock["kind"]},
               "Oracle": {"floor": RH.realized_floor(oracle, true["d"]), "volume": float(oracle.sum())}}
        for pol in POLICIES:
            res = RH.run_policy(true, nominal, s, pol, budget_frac=BUDGET_FRAC, plan0=p0, lam_ref=lam_ref)
            rev = res["revisions"]
            info_free = float(sum(rev[k] for k in range(1, nominal["m"]) if k != s))
            row[pol] = {"floor": RH.realized_floor(res["hx"], true["d"]),
                        "volume": float(res["hx"].sum()),
                        "S": float(res["hx"].sum() / sum(float(v) for r in true["d"] for v in r)),
                        "total_revision_rel": float(rev.sum()) / vol0,
                        "info_free_revision_rel": info_free / vol0,
                        "revision_at_shock_rel": float(rev[s]) / vol0,
                        "fallbacks": res["log"]["fallbacks"], "lp_retries": res["log"]["retries"]}
        rows.append(row)
    summary = {}
    for pol in POLICIES:
        summary[pol] = {
            "realized_floor": float_stats([r[pol]["floor"] for r in rows]),
            "S": float_stats([r[pol]["S"] for r in rows]),
            "total_revision_rel": float_stats([r[pol]["total_revision_rel"] for r in rows]),
            "info_free_revision_rel": float_stats([r[pol]["info_free_revision_rel"] for r in rows]),
            "seasons_with_info_free_revision": int(sum(r[pol]["info_free_revision_rel"] > THRESHOLD for r in rows)),
            "fallback_events": int(sum(r[pol]["fallbacks"] for r in rows)),
            "lp_retries": int(sum(r[pol]["lp_retries"] for r in rows)),
            "floor_gap_to_oracle": float_stats([r["Oracle"]["floor"] - r[pol]["floor"] for r in rows]),
        }
    summary["Oracle"] = {"realized_floor": float_stats([r["Oracle"]["floor"] for r in rows])}
    paired = [r["RH-LR"]["total_revision_rel"] - r["B2"]["total_revision_rel"] for r in rows]
    floor_paired = [r["RH-LR"]["floor"] - r["B2"]["floor"] for r in rows]
    oracle_ok = all(r["Oracle"]["floor"] >= r[pol]["floor"] - 1e-7 for r in rows for pol in POLICIES)
    out = {"experiment": "e07_rolling_shocks", "quick": cfg.quick, "seasons": len(rows),
           "budget_fraction_per_update": BUDGET_FRAC, "threshold_relative": THRESHOLD, "summary": summary,
           "paired_RHLR_minus_B2": {"total_revision_rel": float_stats(paired),
                                    "realized_floor": float_stats(floor_paired)},
           "H12": {"a_RHLR_no_info_free_revision": summary["RH-LR"]["seasons_with_info_free_revision"] == 0,
                   "b_median_RHLR_minus_B2_le_0": statistics.median(paired) <= 0,
                   "c_oracle_floor_dominates": oracle_ok},
           "per_season": rows}
    dump_json(out, cfg.out("e07_rolling_shocks.float.json"))
    dump_json({"experiment": "e07_rolling_shocks", "seconds": timer.seconds()}, cfg.out("timings/e07.json"))
    return out
