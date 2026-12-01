"""e09: the rolling-horizon study of Section 7.5 of the article on the irrigation network.

16 ten-day periods; n = 20, 80, 200 users; 20 independent seasons per cell; variant 'single' (one
terminal per user, laminar after the source-equivalent transformation; RH-LR uses the exact
frontier, checked against LP) and variant 'multi' (2-3 terminals per user, general LP). 1-3 shocks
per season, revealed only at their period. Policies B0, B1 (PL), B1-MM, B1-ALL, B2, RH-LR and the
exploratory RH-LR-D, plus the Oracle; same initial PL plan; budget 10% of the initial plan volume
per update. Seasons run in parallel processes; results are LP-based (float) and paired by season.
"""
from __future__ import annotations

import os
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from lrf import irrigation as IR
from lrf import rh_network as RN
from lrf.store import dump_json, load_json, write_checksums

from .common import Config, Timer

SEED_BASE = 9090
SEED_ALT = 9191
SEED_BOOT = 909
BUDGET_FRAC = 0.10
THRESHOLD = 1e-5
LEAK_SEASONS = 3
LEAK_POLICIES = ("B1", "B2", "RH-LR")


def cells(quick):
    if quick:
        return [(20, "single"), (20, "multi")]
    return [(n, v) for n in (20, 80, 200) for v in ("single", "multi")]


def seasons_per_cell(quick):
    return 2 if quick else 20


def build_seasons(cfg: Config):
    """DATA/e09_seasons.json: seasons and shocks of every cell (deterministic; reused if present)."""
    path = cfg.data / "e09_seasons.json"
    if path.exists():
        obj = load_json(path)
    else:
        obj = {"seed_base": SEED_BASE, "generator": "lrf.irrigation.season + draw_shocks", "cells": []}
        for ci, (n, v) in enumerate(cells(False)):
            rng = random.Random(SEED_BASE + ci)
            out = []
            for si in range(seasons_per_cell(False)):
                s = IR.season(rng, n, v, "demand" if si % 2 == 0 else "count")
                sh = IR.draw_shocks(rng, s)
                out.append({"season": IR.season_to_json(s), "shocks": IR.shocks_to_json(sh)})
            obj["cells"].append({"n": n, "variant": v, "seasons": out})
        dump_json(obj, path, compact=True)
    tasks = []
    for ci, cell in enumerate(obj["cells"]):
        if (cell["n"], cell["variant"]) not in cells(cfg.quick):
            continue
        for si, item in enumerate(cell["seasons"][:seasons_per_cell(cfg.quick)]):
            tasks.append((ci, si, cell["n"], cell["variant"], item))
    return tasks


def run_season(task):
    """All policies on one season (runs in a worker process)."""
    ci, si, n, variant, item = task
    t0 = time.perf_counter()
    s = IR.season_from_json(item["season"])
    shocks = IR.shocks_from_json(item["shocks"])
    (x0, z0), ctr0 = RN.initial_plan(s, "PL")
    F0 = IR.float_view(s)
    lam_ref = RN.plan_floor(x0, F0)
    out = {"cell": ci, "season": si, "n": n, "variant": variant, "cap_mode": s["cap_mode"],
           "shocks": [{"s": sh["s"], "kind": sh["kind"], "duration": sh["duration"]} for sh in shocks],
           "lambda_ref": lam_ref, "plan0_volume_lp_units": float(x0.sum())}
    out["Oracle"] = RN.oracle(s, shocks)
    vol0 = float(x0.sum())
    out["errors"] = {}
    for pol in RN.POLICIES:
        try:
            res = RN.run_policy(s, shocks, pol, (x0, z0), lam_ref, BUDGET_FRAC,
                                exact=(pol == "RH-LR" and variant == "single"))
        except Exception as exc:                       # recorded, never silently dropped
            out["errors"][pol] = f"{type(exc).__name__}: {exc}"
            continue
        log = res.pop("frontier_log", None)
        if log is not None:
            res["frontier"] = summarize_frontier(log, vol0, lam_ref)
        out[pol] = res
    if si < LEAK_SEASONS:
        alt = IR.redraw_hidden(random.Random(SEED_ALT + 1000 * ci + si), shocks, s)
        out["leakage_max_diff"] = {}
        for pol in LEAK_POLICIES:
            try:
                out["leakage_max_diff"][pol] = RN.leakage_check(s, shocks, alt, pol, (x0, z0), lam_ref, BUDGET_FRAC)
            except Exception as exc:
                out["errors"][f"leakage_{pol}"] = f"{type(exc).__name__}: {exc}"
    out["seconds"] = time.perf_counter() - t0
    return out


def summarize_frontier(log, vol0, lam_ref):
    """Frontier metrics of the safe rule (Section 6), and (variant A) exact-versus-LP differences."""
    bmin = [e["lp"]["bmin"] for e in log]
    extra = [max(0.0, e["lp"]["B"] - e["lp"]["bmin"]) for e in log]
    impact = [e["lp"]["lam_free"] - e["lp"]["cap"] for e in log]
    short = [max(0.0, lam_ref - e["lp"]["cap"]) for e in log]
    out = {"mandatory_repair_rel": float(sum(bmin)) / vol0, "target_extra_rel": float(sum(extra)) / vol0,
           "budget_impact_mean": float(np.mean(impact)), "shortfall_max": float(max(short)),
           "decisions": len(log)}
    if log and "exact" in log[0]:
        rel = lambda a, b: abs(a - b) / max(1.0, abs(b))
        same_budget = [e for e in log if not e["lp"]["cap_slack"]]
        out["exact_vs_lp"] = {
            "bmin_rel": max(rel(e["lp"]["bmin"], e["exact"]["bmin"]) for e in log),
            "cap_abs": max((abs(e["lp"]["cap"] - e["exact"]["cap"]) for e in same_budget), default=0.0),
            "cap_decisions_with_budget_slack": len(log) - len(same_budget),
            "B_rel": max(rel(e["lp"]["B"], e["exact"]["B"]) for e in log),
            "knots_max": max(e["exact"]["knots"] for e in log),
            "exact_seconds": float(sum(e["exact"]["seconds"] for e in log)),
        }
    return out


# ---------------------------------------------------------------------- statistics
def describe(vals):
    v = np.asarray(vals, float)
    return {"median": float(np.median(v)), "q25": float(np.quantile(v, 0.25)), "q75": float(np.quantile(v, 0.75)),
            "min": float(v.min()), "max": float(v.max()), "count": int(v.size)}


def boot_median_ci(diffs, rng, reps=2000):
    d = np.asarray(diffs, float)
    meds = np.median(d[rng.integers(0, d.size, size=(reps, d.size))], axis=1)
    return float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


METRICS = ("total_revision_rel", "info_free_revision_rel", "floor", "S", "source_use", "fallbacks",
           "max_true_violation", "lp_seconds", "lp_count")
PAIRS = (("RH-LR", "B2"), ("RH-LR", "B1"), ("RH-LR-D", "B1"), ("RH-LR-D", "RH-LR"))


def summarize(rows, quick):
    rng = np.random.default_rng(SEED_BOOT)
    out = {}
    for n, v in cells(quick):
        cell_rows = [r for r in rows if r["n"] == n and r["variant"] == v]
        rs = [r for r in cell_rows if not r["errors"]]
        if not cell_rows:
            continue
        cell = {"seasons": len(cell_rows), "seasons_without_errors": len(rs), "policies": {}, "paired": {}}
        if not rs:
            out[f"n={n}|{v}"] = cell
            continue
        for pol in RN.POLICIES:
            cell["policies"][pol] = {m: describe([r[pol][m] for r in rs]) for m in METRICS}
            cell["policies"][pol]["seasons_with_info_free_revision"] = int(
                sum(r[pol]["info_free_revision_rel"] > THRESHOLD for r in rs))
        cell["policies"]["Oracle"] = {"floor": describe([r["Oracle"]["floor"] for r in rs]),
                                      "S": describe([r["Oracle"]["S"] for r in rs])}
        for a, b in PAIRS:
            key = f"{a}_minus_{b}"
            cell["paired"][key] = {}
            for m in ("total_revision_rel", "floor", "S"):
                diffs = [r[a][m] - r[b][m] for r in rs]
                lo, hi = boot_median_ci(diffs, rng)
                cell["paired"][key][m] = dict(describe(diffs), ci95=[lo, hi])
        fr = [r["RH-LR"]["frontier"] for r in rs]
        cell["rhlr_frontier"] = {k: describe([f[k] for f in fr]) for k in
                                 ("mandatory_repair_rel", "target_extra_rel", "budget_impact_mean", "shortfall_max")}
        if v == "single":
            ev = [f["exact_vs_lp"] for f in fr]
            cell["exact_vs_lp"] = {k: max(e[k] for e in ev) for k in ("bmin_rel", "cap_abs", "B_rel", "knots_max")}
            cell["exact_vs_lp"]["cap_decisions_with_budget_slack"] = int(sum(e["cap_decisions_with_budget_slack"] for e in ev))
            cell["exact_vs_lp"]["exact_seconds_median"] = float(np.median([e["exact_seconds"] for e in ev]))
        cell["seconds_per_season"] = describe([r["seconds"] for r in rs])
        out[f"n={n}|{v}"] = cell
    return out


def hypotheses(rows, summary):
    errors = sum(len(r["errors"]) for r in rows)
    leak = [r["leakage_max_diff"][p] for r in rows if "leakage_max_diff" in r for p in LEAK_POLICIES
            if p in r["leakage_max_diff"]]
    rows = [r for r in rows if not r["errors"]]
    h = {
        "errors": errors,
        "H13_leakage_max_diff": max(leak) if leak else None,
        "H13": bool(leak) and max(leak) <= 1e-9,
        "H14_max_info_free_RHLR": max(r["RH-LR"]["info_free_revision_rel"] for r in rows),
        "H16_max_true_violation": max(r[p]["max_true_violation"] for r in rows for p in RN.POLICIES),
        "H16_oracle_min_margin": min(r["Oracle"]["floor"] - r[p]["floor"] for r in rows for p in RN.POLICIES),
    }
    h["H14"] = h["H14_max_info_free_RHLR"] <= THRESHOLD
    h["H16"] = errors == 0 and h["H16_max_true_violation"] <= 1e-6 and h["H16_oracle_min_margin"] >= -1e-6
    h15, h17a, h17b, h18 = {}, {}, {}, {}
    for key, cell in summary.items():
        p = cell["paired"]
        h15[key] = all(p[f"RH-LR_minus_{b}"]["total_revision_rel"]["median"] < 0 and
                       p[f"RH-LR_minus_{b}"]["total_revision_rel"]["ci95"][1] < 0 for b in ("B2", "B1"))
        h17a[key] = abs(p["RH-LR_minus_B1"]["floor"]["median"]) <= 0.01
        h17b[key] = p["RH-LR_minus_B1"]["S"]["median"] <= 0
        if "exact_vs_lp" in cell:
            e = cell["exact_vs_lp"]
            h18[key] = e["bmin_rel"] <= 1e-7 and e["cap_abs"] <= 1e-7 and e["B_rel"] <= 1e-7
    h.update(H15=h15, H17a=h17a, H17b=h17b, H18=h18)
    return h


def run(cfg: Config, workers=None):
    timer = Timer()
    tasks = build_seasons(cfg)
    if workers is None:
        workers = max(1, min(6, (os.cpu_count() or 2) // 2))
    order = sorted(tasks, key=lambda t: (-t[2], t[3] != "multi", t[0], t[1]))   # largest seasons first
    rows = []

    def progress(r):
        rows.append(r)
        err = f" ERRORS {r['errors']}" if r["errors"] else ""
        print(f"  e09 season {len(rows)}/{len(order)}: n={r['n']} {r['variant']} #{r['season']} "
              f"{r['seconds']:.0f} s (elapsed {timer.seconds():.0f} s){err}", flush=True)

    if workers == 1:
        for t in order:
            progress(run_season(t))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(run_season, t) for t in order]
            for fut in as_completed(futures):
                progress(fut.result())
    rows.sort(key=lambda r: (r["cell"], r["season"]))
    summary = summarize(rows, cfg.quick)
    out = {"experiment": "e09_network_rh", "quick": cfg.quick, "budget_fraction_per_update": BUDGET_FRAC,
           "threshold_relative": THRESHOLD, "policies": list(RN.POLICIES) + ["Oracle"], "summary": summary,
           "hypotheses": hypotheses(rows, summary), "per_season": rows}
    dump_json(out, cfg.out("e09_network_rh.float.json"))
    dump_json({"experiment": "e09_network_rh", "seconds": timer.seconds(), "workers": workers,
               "per_season_seconds": [[r["cell"], r["season"], r["seconds"]] for r in rows]},
              cfg.out("timings/e09.json"))
    write_checksums(cfg.root, ["DATA/e09_seasons.json"], out_name=f"{cfg.results.name}/SHA256SUMS_e09")
    return out
