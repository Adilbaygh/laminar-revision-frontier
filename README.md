# laminar-revision-frontier

Reproducibility package for the article

> A. Kudaybergenov. *Weighted revision frontiers under laminar capacity constraints: exact
> computation, breakpoint complexity and rolling-horizon plan repair.* Manuscript, 2026.

The archived version of this package is available on Zenodo: <https://doi.org/10.5281/zenodo.24732315>.

The package computes the least weighted L1 revision `M_w(l)` of a reference plan that guarantees
every user at least the share `l` of its demand under individual bounds and capacities on a
laminar family of user groups. The frontier is computed as one exact piecewise-linear function on
`[0, l_max]` in rational arithmetic (`fractions.Fraction`); the package also recovers an optimal
revised plan, inverts the frontier for a revision budget, checks every result against an
independent linear program (SciPy/HiGHS), and contains the rolling-horizon irrigation study of the
article. Equation, theorem, table, figure and section numbers in the code and below refer to the
article.

## What is checked, and where

| Object in the article | Code | Test | Experiment -> result file |
|---|---|---|---|
| Domain (2.3), projection (2.4) | `lrf.laminar` | `test_degeneracy.py` | e01 -> `e01_exactness.*.json` |
| Equal-weight value (3.1) and antichain certificate (3.2), Theorem 3.1 | `lrf.frontier` | `test_frontier.py` | e01 |
| Weighted value (3.3), Theorem 3.2; exact piecewise-linear frontier | `lrf.frontier.weighted_frontier` | `test_frontier.py`, `test_examples.py` | e01 |
| Optimal plan recovery (Section 3.3) | `lrf.recover` | `test_recover.py` | e01 |
| Budget inverse (3.4), LP reference and its dual (Table 1) | `lrf.pwl`, `lrf.lp_reference` | `test_lp_reference.py` | e01 |
| Worked examples (Example 3.1, Figure 1) | `lrf.constructions` | `test_examples.py` | e01 |
| Optimal plan path (Proposition 3.1) | `lrf.recover.path_checks` | `test_solution_path.py` | e05 -> `e05_solution_path.exact.json` |
| Breakpoint bounds n + r m and n + sum_v r_v (Theorem 4.1), m + n(5 log2 n + 4) (Theorem 4.2) | `lrf.frontier.breakpoint_bounds` | `test_bounds.py` | e02 -> `e02_breakpoints.exact.json` |
| Chain of Example 4.1 (19 > n + m = 13 breakpoints, Figure 2); doubling family of Theorem 4.3 ((n/2) log2 n breakpoints in (0, 1/2], Table 2, Figure 3); star family with 2n - 2 breakpoints | `lrf.constructions` | `test_bounds.py`, `test_examples.py` | e02 |
| Scaled copies of Lemma 4.1 and Proposition 4.1 ((n/2) log2 r breakpoints in (0, 1/2] for n up to 4096 and up to 256 copies; the conditions of the lemma are checked exactly; Figure 4) | `lrf.constructions.r_copies_family` | `test_bounds.py` | e02 |
| Proposition 4.1 for every r: weight-shift identity of Lemma 4.2 (exact, on the 1200 instances of Table 1), shifted copies for r that is not a power of two ((n/2) floor(log2 r) breakpoints in (0, 1/2], 33 combinations, n up to 1024), the case r = 1, and the upper bound on random perfect binary trees | `lrf.constructions.general_r_family`, `lrf.constructions.perfect_binary_sum_rv_bound` | `test_general_r.py` | e10 -> `e10_general_r.exact.json` |
| Random instances with binding capacities, frontier size and time against n, r and shape (Section 7.3) | `lrf.generators`, `lrf.frontier` | `test_bounds.py` | e02, e08 -> `e08_scaling.exact.json`, `timings/e08_scaling.json` |
| Source-equivalent form of a fixed-route lossy tree, (5.1)-(5.2), Theorem 5.1 | `lrf.transform` | `test_transform.py` | e03 -> `e03_loss_transform.*.json` |
| Repair selected by the net metric (Theorem 5.2) and the tail shares of Section 7.4 | `experiments/e03_loss_transform.py` | `test_transform.py` | e03 |
| Rolling horizon without new information (Proposition 6.1, Section 7.5) | `lrf.rolling` | `test_rolling.py` | e06 -> `e06_time_consistency.float.json` |
| Rolling-horizon irrigation study (Section 7.5, Table 3, Figure 5): 16 ten-day periods, 20, 80 or 200 users, one or 2-3 terminals per user, 1-3 shocks per season; leakage test; exact frontier against LP in the laminar variant | `lrf.irrigation`, `lrf.rh_network` | `test_irrigation.py` | e09 -> `e09_network_rh.float.json` |
| Supplementary, not in the article: formula (3.3) with the residual rank of a network polymatroid | `lrf.polymatroid` | `test_polymatroid.py` | e04 -> `e04_polymatroid.*.json` |
| Supplementary, not in the article: one persistent shock per season, small seasons | `lrf.rolling.run_policy` | `test_rolling.py` | e07 -> `e07_rolling_shocks.float.json` |

Figures 1-5 of the article are `results/figures/fig01_examples`, `fig02_chain`, `fig03_balanced`,
`fig04_rcopies` and `fig10_e09_revisions` (PDF and PNG); the other figures are supplementary.
All captions are in `results/figures/captions.md`.

## Hypotheses of the rolling-horizon experiments

The hypotheses were written down before the runs. The result files store the verdicts under
these labels.

| Label | Experiment | Hypothesis | Outcome |
|---|---|---|---|
| H11 | e06 | Without new information, re-optimization with period-wise leximin floors (PL) and RH-LR never revise the plan by more than 1e-5 of its volume; re-optimization with one global max-min floor (MM) revises it in at least half of the seasons | confirmed |
| H12 | e07 | RH-LR makes no revision without new information; the median paired revision RH-LR - B2 is at most 0; no policy floor exceeds the Oracle floor | confirmed |
| H13 | e09 | Plans made before the first reveal do not depend on the hidden values of the shocks (largest difference at most 1e-9) | confirmed |
| H14 | e09 | RH-LR makes no revision without new information above 1e-5 of the initial plan volume | confirmed |
| H15 | e09 | In every cell, the paired median of the total revision RH-LR - B2 and RH-LR - B1 and the upper end of its bootstrap 95% interval are below 0 | confirmed in 6 of 6 cells |
| H16 | e09 | Executed plans violate the true constraints by at most 1e-6 (relative), and no policy floor exceeds the Oracle floor by more than 1e-6 | confirmed |
| H17a | e09 | The paired median floor difference RH-LR - B1 is at most 0.01 in absolute value | confirmed in 6 of 6 cells |
| H17b | e09 | The paired median of the seasonal satisfaction difference S(RH-LR) - S(B1) is at most 0 | refuted in 4 of 6 cells |
| H18 | e09 | In the laminar variant, the exact B_min and B agree with the LP values to a relative 1e-7, and Lambda to an absolute 1e-7 | confirmed in 3 of 3 cells |
| H19 | e10 | The weight-shift identity M_{w+c} = M_w + c M_1 holds exactly at all knots of the 1200 random instances, and the breakpoints of M_{w+c} are the union of those of M_w and M_1 | confirmed |
| H20 | e10 | In 33 combinations with r not a power of two, the shifted copies have exactly r distinct weights, the knots of the unshifted family, a common domain endpoint above 1/2 and at least (n/2) floor(log2 r) breakpoints in (0, 1/2]; for r = 1 the equal-weight instance has n breakpoints | confirmed |
| H21 | e10 | K <= n + sum_v r_v <= n(t + 1) + n r / 2^t - r with t = floor(log2 r) on the shifted copies and on 190 random perfect binary trees | confirmed |

## Identifiers with historical names

Some identifiers come from working notes that preceded the article. They are kept so that the
data and result files stay byte-identical with the reported run:

| Identifier | Meaning in the article |
|---|---|
| `lrf.generators.v2_rational`, instance names `v2r_*` | random rational generator of the 1200 instances of Section 7.2 |
| `lrf.transform.lossy_tree_v2`, `DATA/e03_lossy_v2.json`, `SEED_LOSSY_V2` | random fixed-route lossy trees for Theorem 5.1 (240 trees, Section 7.4) |
| `example_9_1`, `example_9_2`, `EXAMPLE_9_*` | Example 3.1 (a) and (b) |
| `antichain_13_eq_Y_minus_F`, `antichain_13_eq_14` (e01) | antichain recursion (3.2) against Y_root - F_root, and against the enumeration of all antichains |
| `breakpoints_match_review`, `lmax_match_review`, `M0_match_review` (e01) | the chain of Example 4.1 matches the reference values stored in `lrf.constructions` |
| `bound_review_log_floor`, `within_review_log`, `review_log` (e02, e08) | the bound m + n(5 log2 n + 4) of Theorem 4.2, rounded down |
| `h8b_theorem`, `h8b_lp_check` (e03) | checks of Theorem 5.2 |
| `H11`-`H18` | hypotheses listed above |
| RH-LR-D (e09) | exploratory variant of RH-LR whose budget is added to the mandatory repair (Section 7.5) |

## Requirements

Python 3.10 or newer; `numpy`, `scipy` (HiGHS through `scipy.optimize.linprog`), `matplotlib`,
`pytest`. The reported run used Python 3.13.5, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2 and
pytest 9.2.0 on Windows 10 with an AMD Ryzen 5 5500U (`results/environment.json`).

```
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell;  Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip freeze > requirements-lock.txt                              # Linux/macOS, PowerShell 7
python -m pip freeze | Set-Content -Encoding ascii requirements-lock.txt   # Windows PowerShell 5.1
```

Windows PowerShell 5.1 writes `>` redirections as UTF-16; the second form keeps the lock file ASCII.
`requirements-lock.txt` in this repository records the environment of the reported run.

## Running

```
python -m pytest -q                 # unit and property tests (a few seconds)
python main.py all --quick          # smoke test, writes results_quick/ (under a minute)
python main.py all                  # full run, writes results/ (see the timings files)
python main.py verify               # re-check results/SHA256SUMS and results/SHA256SUMS_e09
```

Single steps: `python main.py data | e01 | ... | e08 | e10 | figures | env | checksums`. `all` includes e10
(a few minutes).

e09 is long (about 100 minutes with 6 worker processes on the reference laptop; see
`results/timings/e09.json`) and runs separately:

```
python main.py e09 --workers 6      # writes results/e09_network_rh.float.json and results/SHA256SUMS_e09
python main.py figures              # adds fig10 and fig11 when the e09 results exist
python main.py e09 --quick          # two small seasons per variant, a few seconds
```

## Outputs

* `results/*.exact.json` - exact, deterministic results (Fractions as `"num/den"` strings);
  byte-identical on every machine; listed in `results/SHA256SUMS` together with `DATA/`.
* `results/*.float.json` - LP-based comparisons and rolling-horizon simulations (solver
  dependent at the level of tolerances and tie-breaking; not checksummed).
* `results/timings/*.json` - wall times, machine dependent.
* `results/figures/*.pdf|png` and `results/figures/captions.md` - every figure is drawn from
  the result files by `experiments/make_figures.py`.
* `results/environment.json` - Python, library versions, platform, CPU count, RAM, solver
  configuration (HiGHS defaults, presolve on, thread count not set).

`.gitattributes` stores `DATA/` and `results/` byte-exact, so `python main.py verify` also
succeeds in a clone on Windows.

## Data

All instances are synthetic and generated by seeded `random.Random` streams with integer
draws only; the order of draws is documented in each generator. `python main.py data` writes
them to `DATA/` (rational numbers as strings); deleting a file regenerates the same bytes.

| File | Generator | Seed |
|---|---|---|
| `e01_rational_laminar.json` (1200) | `lrf.generators.v2_rational` | 301126 |
| `e02_shaped.json` (480) | `lrf.generators.shaped` | 301128 |
| `families/balanced_{n}.json`, n = 2..512 | `lrf.constructions.balanced_double` | deterministic |
| `e03_lossy_v2.json` (240) | `lrf.transform.lossy_tree_v2` | 301127 |
| `e03_lossy_irrigation.json` (200) | `lrf.transform.lossy_tree_irrigation` | 303 |
| `e04_networks.json` (120) | `lrf.polymatroid.network_instance` | 33 |
| `e06_rh_infofree.json` (50) | `lrf.generators.rh_instance` | 2026 |
| `e07_rh_shocks.json` (40) | `lrf.generators.rh_instance`, `rh_shock` | 7070 |
| `e09_seasons.json` (6 cells x 20 seasons, compact JSON) | `lrf.irrigation.season`, `draw_shocks` | 9090 + cell |

e08 regenerates its instances from seed 404 (up to 10 000 leaves) and does not store them.
Evaluation points use seed 515. The `--quick` mode reads prefixes of the same files.

## Tolerances

Exact checks are equalities in rational arithmetic. LP comparisons report the relative error
`|LP - exact| / max(1, |exact|)`; acceptance threshold 1e-7. Rolling-horizon stages keep the
optimum of the previous stage within a relative 1e-7; a stage that turns numerically infeasible
is retried with 10x and 100x looser tolerance, and the number of retries is reported.

e09 specifics: LP volumes and times are in units of 1000 m3 and 1000 s; later stages keep the
volume optimum within 1e-12 (relative) because Omega reacts strongly to the volume level; an old
plan that is feasible and optimal for the first three stages within the stage tolerances is kept;
revision budgets get a relative slack of 1e-6 (retried with 1e-5, 1e-4); leximin blocking is read
from LP dual multipliers and verified individually when the multipliers are small. Seasons run in
parallel processes; any exception is recorded per policy and season, never dropped.

## Layout

```
main.py                 entry point
src/lrf/                library: pwl, laminar, frontier, recover, lp_reference, constructions,
                        generators, transform, polymatroid, rolling, irrigation, rh_network, store
experiments/            e01-e09, data sets (common.py), figures (make_figures.py)
tests/                  pytest suite
DATA/                   generated instances (deterministic)
results/                exact and float results, timings, figures, checksums
```

## Citation and licence

Please cite the article and the archived version of this package (<https://doi.org/10.5281/zenodo.24732315>);
`CITATION.cff` gives its metadata. The code is
licensed under the MIT License (`LICENSE`); the generated instances in `DATA/` and the results
and figures in `results/` under CC BY 4.0 (`LICENSE-DATA.md`).
