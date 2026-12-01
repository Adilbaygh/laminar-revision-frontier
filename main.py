"""Entry point: python main.py {all,data,e01,...,e10,figures,env,checksums,verify} [--quick] [--workers N]

  all        data + e01..e08, e10 + figures + env + checksums (e09 is long and runs separately)
  data       build the DATA/ instance files (deterministic; existing files are reused)
  eNN        one experiment; e09 runs its seasons in N worker processes
  figures    figures from the result files
  env        results/environment.json
  checksums  results/SHA256SUMS over *.exact.json and DATA/ files
  verify     check results/SHA256SUMS
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experiments import common                                    # noqa: E402
from experiments import (e01_exactness, e02_breakpoints, e03_loss_transform, e04_polymatroid,  # noqa: E402
                         e05_solution_path, e06_time_consistency, e07_rolling_shocks, e08_scaling,
                         e09_network_rh, e10_general_r)
from lrf.store import dump_json, environment_record, verify_checksums, write_checksums  # noqa: E402

EXPERIMENTS = {
    "e01": e01_exactness.run, "e02": e02_breakpoints.run, "e03": e03_loss_transform.run,
    "e04": e04_polymatroid.run, "e05": e05_solution_path.run, "e06": e06_time_consistency.run,
    "e07": e07_rolling_shocks.run, "e08": e08_scaling.run, "e10": e10_general_r.run,
}


def build_data(cfg):
    common.laminar_set(cfg)
    common.shaped_set(cfg)
    common.balanced_raws(cfg)
    common.lossy_sets(cfg)
    common.network_set(cfg)
    common.rh_infofree_set(cfg)
    common.rh_shock_set(cfg)


def checksums(cfg):
    out, n = write_checksums(cfg.root, [f"{cfg.results.name}/*.exact.json", "DATA/e0[1-8]*.json", "DATA/families/*.json"],
                             out_name=f"{cfg.results.name}/SHA256SUMS")
    print(f"wrote {out.relative_to(cfg.root)} ({n} files)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["all", "data", "figures", "env", "checksums", "verify", "e09", *EXPERIMENTS])
    ap.add_argument("--quick", action="store_true", help="small smoke-test sizes, results go to results_quick/")
    ap.add_argument("--workers", type=int, default=None, help="worker processes for e09 (default: min(6, CPUs/2))")
    args = ap.parse_args(argv)
    cfg = common.Config(ROOT, quick=args.quick)
    cfg.results.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.command in ("data", "all"):
        build_data(cfg)
        print("data ready")
    if args.command in EXPERIMENTS:
        EXPERIMENTS[args.command](cfg)
        print(f"{args.command} done")
    if args.command == "e09":
        e09_network_rh.build_seasons(cfg)
        e09_network_rh.run(cfg, workers=args.workers)
        print("e09 done")
    if args.command == "all":
        for name, fn in EXPERIMENTS.items():
            t1 = time.perf_counter()
            fn(cfg)
            print(f"{name} done in {time.perf_counter() - t1:.1f} s", flush=True)
    if args.command in ("figures", "all"):
        from experiments import make_figures
        make_figures.run(cfg)
        print("figures done")
    if args.command in ("env", "all"):
        dump_json(environment_record(), cfg.out("environment.json"))
        print("environment recorded")
    if args.command in ("checksums", "all"):
        checksums(cfg)
    if args.command == "verify":
        bad_all = []
        for name in ("SHA256SUMS", "SHA256SUMS_e09"):
            if not (cfg.results / name).exists():
                continue
            total, bad = verify_checksums(cfg.root, sums_name=f"{cfg.results.name}/{name}")
            print(f"{name}: verified {total} files, mismatches: {len(bad)}")
            for b in bad:
                print("  MISMATCH", b)
            bad_all += bad
        return 1 if bad_all else 0
    print(f"total {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
