"""Figures from the result files only (vector PDF + 300 dpi PNG). Captions: results/figures/captions.md.

Palette: categorical slots 1-6 of the reference palette (validated: adjacent CVD dE >= 11.8,
all-pairs for slots 1-3), always with a second channel (marker, line style or axis label).
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lrf.store import load_json  # noqa: E402

from .common import Config  # noqa: E402

Q = Fraction
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
MARKERS = ["o", "s", "^", "D", "v", "P"]
LINES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.5, "lines.markersize": 5, "legend.frameon": False, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

CAPTIONS = {}


def _save(fig, cfg, name, caption):
    out = cfg.results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    CAPTIONS[name] = caption


def _knots(rows):
    return [float(Q(x)) for x, _ in rows], [float(Q(v)) for _, v in rows]


def fig_examples(cfg, e01):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw={"wspace": 0.35})
    for ax, key, title in ((axes[0], "example_9_1", "(a) equal weights"),
                           (axes[1], "example_9_2", "(b) weights 1, 2, 4")):
        knots = e01["examples"][key]["knots"]
        xs, vs = _knots(knots)
        ax.plot(xs, vs, color=SLOTS[0], marker="o", markersize=5)
        for k, ((xq, vq), x, v) in enumerate(zip(knots, xs, vs)):
            if k == len(xs) - 1:
                off, ha, va = (-8, 0), "right", "center"         # end of the domain: label to the left
            elif v == vs[0] and k == 0:
                off, ha, va = (3, 7), "left", "bottom"           # domain start: label above-right
            elif v == vs[0]:
                off, ha, va = (3, -7), "left", "top"             # end of the initial plateau: below-right
            else:
                off, ha, va = (7, -5), "left", "top"             # rising part: label below-right
            ax.annotate(f"({xq}, {vq})", (x, v), textcoords="offset points", xytext=off, ha=ha, va=va,
                        fontsize=7, color=INK2)
        ax.margins(x=0.08, y=0.12)
        ax.set_title(title, loc="left")
        ax.set_xlabel(r"guarantee level $\ell$")
        ax.set_ylabel(r"minimal revision $M(\ell)$")
    _save(fig, cfg, "fig01_examples",
          "Exact revision frontiers M(l) of Example 3.1 (Figure 1 of the article), computed in rational "
          "arithmetic; markers are the knots (labels give l and M(l)). (a) Two periods x two users, "
          "equal weights, M(l) = 4 + 40 max(0, l - 1/5) on [0, 2/5]. (b) One resource, weights 1, 2, 4.")


def fig_chain(cfg, e01):
    ch = e01["examples"]["chain"]
    xs, vs = _knots(ch["knots"])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    ax = axes[0]
    ax.plot(xs, vs, color=SLOTS[0], linewidth=1.2)
    ax.plot(xs[1:-1], vs[1:-1], linestyle="none", marker="o", markersize=3.5, color=SLOTS[0])
    ax.set_title(rf"(a) $M(\ell)$: {ch['interior_breakpoints']} breakpoints > $n + m$ = {ch['n_plus_m']}", loc="left")
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$M(\ell)$")
    ax = axes[1]
    sl = [float(Q(s)) for s in ch["slopes"]]
    ax.step(xs[:-1] + [xs[-1]], sl + [sl[-1]], where="post", color=SLOTS[1])
    ax.set_title(r"(b) slope of $M(\ell)$ on each piece", loc="left")
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel("slope")
    _save(fig, cfg, "fig02_chain",
          "Chain of Example 4.1 (Figure 2 of the article; 8 leaves, 5 nested prefix resources, 8 distinct weights): the exact frontier has 19 "
          "interior breakpoints, more than n + m = 13, so the linear equal-weight count does not extend to "
          "arbitrary weights. (a) M(l) with breakpoints; (b) its slope, nondecreasing (M is convex).")


def fig_balanced(cfg, e02):
    rows = e02["balanced"]
    n = [r["n"] for r in rows]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    series = [
        ([r["bound_review_log_floor"] for r in rows], r"upper bound $m + n(5\log_2 n + 4)$", LINES[3], None),
        ([r["bound_n_plus_sum_rv"] for r in rows], r"upper bound $n + \sum_v r_v$", LINES[1], None),
        ([r["K"] for r in rows], "breakpoints K (exact)", "none", MARKERS[0]),
        ([r["protected"] for r in rows], r"breakpoints with $\ell \leq 1/2$", "none", MARKERS[1]),
        ([r["lower_bound_n_half_log2_n"] for r in rows], r"lower bound $(n/2)\log_2 n$", LINES[0], None),
    ]
    for k, (ys, label, ls, mk) in enumerate(series):
        ax.plot(n, ys, linestyle=ls, marker=mk, color=SLOTS[k], label=label, markersize=5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("number of leaves n")
    ax.set_ylabel("count")
    ax.legend(loc="upper left")
    _save(fig, cfg, "fig03_balanced",
          "Doubling family of Theorem 4.3 (Figure 3 of the article; perfect binary trees, n distinct weights): exact "
          "breakpoint counts K and the breakpoints with l <= 1/2 against the lower bound (n/2) log2 n and the upper "
          "bounds n + sum_v r_v (Theorem 4.1) and m + n(5 log2 n + 4) (Theorem 4.2). The count in (0, 1/2] equals "
          "the lower bound for every n, so the worst case is Theta(n log n).")


def fig_rcopies(cfg, e02):
    rows = e02["r_copies"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for ax, xkey, ykey, marker, slot, xlabel, ylabel, title in (
            (axes[0], "lower_bound_n_half_log2_r", "protected", "o", 0, r"$(n/2)\log_2 r$",
             r"breakpoints with $\ell \leq 1/2$", "(a) lower bound attained"),
            (axes[1], "upper_bound_n_log2r_plus_2", "K", "s", 1, r"$n(\log_2 r + 2)$",
             "breakpoints K", "(b) below the upper bound")):
        xs = [r[xkey] for r in rows]
        ys = [r[ykey] for r in rows]
        lo, hi = min(xs + ys) / 1.5, max(xs + ys) * 1.5
        ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=0.8, linestyle="--", label="y = x")
        ax.plot(xs, ys, linestyle="none", marker=marker, color=SLOTS[slot], label="instances")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.legend(loc="upper left")
    nmin, nmax = min(r["n"] for r in rows), max(r["n"] for r in rows)
    cmax = max(r["copies"] for r in rows)
    miss = sum(1 for r in rows if not r["attains_lower"])
    if miss:
        part_a = f"(a) The protected count misses (n/2) log2 r in {miss} of {len(rows)} instances"
    elif all(r.get("protected_equals_lower", False) for r in rows):
        part_a = "(a) The protected count equals (n/2) log2 r in every instance"
    else:
        part_a = "(a) The protected count is at least (n/2) log2 r in every instance"
    over = sum(1 for r in rows if not r["within_upper"])
    part_b = "(b) K stays below n(log2 r + 2)" if not over else f"(b) K exceeds n(log2 r + 2) in {over} instances"
    _save(fig, cfg, "fig04_rcopies",
          f"Scaled-copies family of Lemma 4.1 and Proposition 4.1 (Figure 4 of the article; dependence on the "
          f"number r of distinct weights, separate from the Theta(n log n) family of fig03): n/q copies of the "
          f"q-leaf balanced instance reusing the same q = r weights under a non-binding perfect binary tree; the "
          f"demands of copy c are scaled by s_c in [1, 5/4) so that the knot sets of the copies are disjoint and "
          f"lie inside the common domain (Lemma 4.1). n = {nmin}-{nmax}, up to {cmax} copies, log-log axes. "
          f"{part_a}; {part_b}"
          + ("; hence Theta(n log(1 + r)) in this class." if not miss and not over else "."))


def fig_random(cfg, e02):
    per = e02["random_shapes"]["per_instance"]
    shapes = ["random", "binary", "star", "chain"]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2), sharey=False)
    for ax, shape in zip(axes, shapes):
        pts = [(p["bound_n_plus_sum_rv"], p["K"]) for p in per if p["group"].startswith(shape + "|")]
        xs, ys = zip(*pts)
        lim = max(xs) * 1.05
        ax.plot([0, lim], [0, lim], color=INK2, linewidth=0.8, linestyle="--")
        ax.plot(xs, ys, linestyle="none", marker="o", markersize=3, color=SLOTS[0], alpha=0.6)
        ax.set_title(shape, loc="left")
        ax.set_xlabel(r"$n + \sum_v r_v$")
    axes[0].set_ylabel("breakpoints K")
    _save(fig, cfg, "fig05_random_bounds",
          "Random instances with binding capacities (Section 7.3; four tree shapes, n = 4-32, r in {1, 3, n}, 10 per cell): "
          "exact breakpoint count K against the resource-specific bound n + sum_v r_v (dashed: y = x). "
          "No instance exceeds the bound.")


def fig_infofree(cfg, e06):
    pols = ["MM", "PL", "RH-LR"]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for k, pol in enumerate(pols):
        ys = [r[pol]["relative_revision"] for r in e06["per_season"]]
        span = max(1, len(ys) - 1)
        xs = [k - 0.2 + 0.4 * j / span for j in range(len(ys))]
        ax.plot(xs, ys, linestyle="none", marker=MARKERS[k], color=SLOTS[k], markersize=4, alpha=0.8)
    ax.set_xticks(range(len(pols)))
    ax.set_xticklabels(["MM (global floor)", "PL (period leximin)", "RH-LR (safe rule)"])
    ax.set_ylabel("revision without new information\n(share of plan volume)")
    _save(fig, cfg, "fig06_infofree",
          "Rolling horizon without new information (Proposition 6.1; truth = forecast, exact execution): total revision of the "
          "plan per season as a share of its volume. MM re-optimises the global floor and revises the plan in "
          "many seasons; PL and the safe RH-LR rule keep the plan (values at numerical zero).")


def fig_shocks(cfg, e07):
    pols = ["B0", "B1", "B1-MM", "B2", "RH-LR"]
    rows = e07["per_season"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    data_rev = [[r[p]["total_revision_rel"] for r in rows] for p in pols]
    data_gap = [[r["Oracle"]["floor"] - r[p]["floor"] for r in rows] for p in pols]
    for ax, data, ylabel, title in ((axes[0], data_rev, "total revision (share of plan)", "(a) plan changes"),
                                    (axes[1], data_gap, "Oracle floor minus realized floor", "(b) guarantee loss")):
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": INK, "linewidth": 1.2},
                        flierprops={"marker": "o", "markersize": 3, "markeredgecolor": INK2})
        for k, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(SLOTS[k])
            patch.set_alpha(0.55)
            patch.set_edgecolor(INK2)
        ax.set_xticks(range(1, len(pols) + 1))
        ax.set_xticklabels(pols)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
    _save(fig, cfg, "fig07_shocks",
          "Preliminary study, not reported in the article: rolling horizon with one persistent shock per season (paired seasons, same initial plan, budget 10% of "
          "the initial plan volume per update). (a) Total plan revision; (b) realized guarantee below the Oracle "
          "that knows the shock in advance. B0 static repair, B1 re-optimisation (PL), B1-MM ablation, B2 budgeted "
          "MM, RH-LR safe rule.")


def fig_tail(cfg, e03f, e03x):
    per = e03x["metric_study"]["per_tree"]
    net = [float(Q(p["net_share"])) for p in per]
    plan = [float(Q(p["plan_share"])) for p in per]
    se = e03f["source_equivalent_metric_tail_share_range"]["per_tree"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=0.8, linestyle="--", label="y = x")
    ax.plot(plan, net, linestyle="none", marker="o", markersize=3.5, color=SLOTS[0], alpha=0.7, label="trees")
    ax.set_xlabel("tail users' share of the plan")
    ax.set_ylabel("tail users' share of the cut")
    ax.set_title("(a) net-volume metric", loc="left")
    ax.legend(loc="lower right")
    ax = axes[1]
    order = sorted(range(len(se)), key=lambda i: plan[i])
    for pos, i in enumerate(order):
        ax.plot([pos, pos], se[i], color=SLOTS[2], linewidth=1.0)
    ax.plot(range(len(order)), [plan[i] for i in order], linestyle="none", marker="_", color=INK, markersize=5,
            label="share of the plan")
    ax.plot(range(len(order)), [net[i] for i in order], linestyle="none", marker="o", markersize=2.5,
            color=SLOTS[0], label="net metric")
    ax.plot([], [], color=SLOTS[2], label="source-equivalent: range over optima")
    ax.set_xlabel("trees (sorted by plan share)")
    ax.set_ylabel("tail users' share of the cut")
    ax.set_title("(b) metric changes who is cut", loc="left")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    _save(fig, cfg, "fig08_tail_share",
          "Who bears a pure repair (l = 0) on irrigation-like lossy trees (Theorem 5.2, Section 7.4). Tail users are "
          "the ceil(n/4) users with the largest loss factor g. (a) With the net-volume metric the tail share of the "
          "source-equivalent volume removed from the plan against their share of the plan; (b) with the source-equivalent metric the "
          "optimum is not unique: vertical bars give the attainable range of the tail share over all optimal "
          "repairs.")


def fig_scaling(cfg, e08t):
    rows = e08t["rows"]
    shapes = ["binary", "star", "random", "chain"]
    rs = [1, 5, 20, "n"]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.4), sharey=True)
    for ax, shape in zip(axes, shapes):
        for k, r in enumerate(rs):
            pts = sorted((row["n"], row["frontier"]["median_s"]) for row in rows
                         if row["shape"] == shape and row["r_param"] == r)
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, marker=MARKERS[k], linestyle=LINES[k], color=SLOTS[k], label=f"r = {r}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(shape, loc="left")
        ax.set_xlabel("n")
    axes[0].set_ylabel("exact frontier time (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    _save(fig, cfg, "fig09_scaling",
          "Wall time (median of up to five repeats; Section 7.3) of the complete exact frontier against n for four tree shapes "
          "and r distinct weights. Times are machine dependent (see results/environment.json).")


E09_POLICIES = ["B0", "B1", "B1-MM", "B1-ALL", "B2", "RH-LR", "RH-LR-D"]


def _e09_cells(e09):
    """Cells ordered by n, then one-terminal before multi-terminal (JSON keys are sorted as text)."""
    def key(k):
        n, v = k.split("|")
        return int(n.split("=")[1]), v != "single"
    return sorted(e09["summary"].keys(), key=key)


def fig_e09_revisions(cfg, e09):
    """Figure 5 of the article: rows are the network variants, columns the numbers of users. The figure is
    drawn at its printed width (about 6.3 in), so the font sizes below are the printed sizes."""
    keys = _e09_cells(e09)
    rows = e09["per_season"]
    sizes = sorted({int(k.split("|")[0].split("=")[1]) for k in keys})
    variants = [v for v in ("single", "multi") if any(k.endswith("|" + v) for k in keys)]
    fig, axes = plt.subplots(len(variants), len(sizes), figsize=(6.3, 1.9 * len(variants)), squeeze=False)
    for i, v in enumerate(variants):
        for j, n in enumerate(sizes):
            ax = axes[i][j]
            rs = [r for r in rows if r["n"] == n and r["variant"] == v]
            if not rs:
                ax.axis("off")
                continue
            data = [[r[p]["total_revision_rel"] for r in rs] for p in E09_POLICIES]
            bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": INK, "linewidth": 1.1},
                            flierprops={"marker": "o", "markersize": 2.5, "markeredgecolor": INK2})
            for k, patch in enumerate(bp["boxes"]):
                patch.set_facecolor((SLOTS + ["#6a4ce2"])[k % 7])
                patch.set_alpha(0.55)
                patch.set_edgecolor(INK2)
            ax.set_xticks(range(1, len(E09_POLICIES) + 1))
            ax.set_xticklabels(E09_POLICIES, fontsize=8, rotation=45, ha="right", rotation_mode="anchor")
            ax.set_title(f"{n} users, variant {'A' if v == 'single' else 'B'}", loc="left", fontsize=9)
            if j == 0:
                ax.set_ylabel("total revision\n(share of plan)")
    fig.tight_layout()
    _save(fig, cfg, "fig10_e09_revisions",
          "Rolling-horizon irrigation study (Figure 5 of the article, Section 7.5; 16 ten-day periods, 1-3 shocks per season, budget 10% of the "
          "initial plan volume per update): total plan revision per season as a share of the initial plan, "
          "by policy. Columns: 20, 80 and 200 users; rows: variant A (one terminal per user) and variant B "
          "(two or three terminals per user). RH-LR-D is the exploratory variant whose budget is added to the "
          "mandatory repair.")


def fig_e09_paired(cfg, e09):
    keys = _e09_cells(e09)
    pairs = [("RH-LR_minus_B2", "RH-LR - B2"), ("RH-LR_minus_B1", "RH-LR - B1"), ("RH-LR-D_minus_B1", "RH-LR-D - B1")]
    metrics = [("total_revision_rel", "revision (share of plan)"), ("floor", "realized floor"), ("S", "seasonal S")]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 0.35 * len(keys) * len(pairs) + 1.2), sharey=True)
    labels = []
    for mi, (m, mlabel) in enumerate(metrics):
        ax = axes[mi]
        y = 0
        for key in keys:
            for k, (pk, plabel) in enumerate(pairs):
                st = e09["summary"][key]["paired"][pk][m]
                lo, hi = st["ci95"]
                ax.plot([lo, hi], [y, y], color=SLOTS[k], linewidth=1.6)
                ax.plot([st["median"]], [y], marker=MARKERS[k], color=SLOTS[k], markersize=4.5)
                if mi == 0:
                    labels.append(f"{key.replace('|', ', ')}: {plabel}")
                y += 1
            y += 0.5
        ax.axvline(0, color=INK2, linewidth=0.8, linestyle="--")
        ax.set_title(mlabel, loc="left", fontsize=8)
    ticks = []
    y = 0
    for key in keys:
        for _ in pairs:
            ticks.append(y)
            y += 1
        y += 0.5
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels(labels, fontsize=6)
    axes[0].invert_yaxis()
    fig.tight_layout()
    _save(fig, cfg, "fig11_e09_paired",
          "Paired differences between policies over the same seasons: median (marker) and bootstrap 95% "
          "interval of the median (line; 2000 resamples of seasons), for total revision, realized floor and "
          "seasonal satisfaction S, per size and network variant.")


def run(cfg: Config):
    res = cfg.results
    e01 = load_json(res / "e01_exactness.exact.json")
    e02 = load_json(res / "e02_breakpoints.exact.json")
    fig_examples(cfg, e01)
    fig_chain(cfg, e01)
    fig_balanced(cfg, e02)
    fig_rcopies(cfg, e02)
    fig_random(cfg, e02)
    fig_tail(cfg, load_json(res / "e03_loss_transform.float.json"), load_json(res / "e03_loss_transform.exact.json"))
    fig_infofree(cfg, load_json(res / "e06_time_consistency.float.json"))
    fig_shocks(cfg, load_json(res / "e07_rolling_shocks.float.json"))
    fig_scaling(cfg, load_json(res / "timings" / "e08_scaling.json"))
    if (res / "e09_network_rh.float.json").exists():
        e09 = load_json(res / "e09_network_rh.float.json")
        fig_e09_revisions(cfg, e09)
        fig_e09_paired(cfg, e09)
    lines = ["# Figure captions", ""]
    for name in sorted(CAPTIONS):
        lines += [f"**{name}.** {CAPTIONS[name]}", ""]
    (res / "figures" / "captions.md").write_text("\n".join(lines), encoding="utf-8")
