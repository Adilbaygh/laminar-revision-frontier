# Figure captions

**fig01_examples.** Exact revision frontiers M(l) of Example 3.1 (Figure 1 of the article), computed in rational arithmetic; markers are the knots (labels give l and M(l)). (a) Two periods x two users, equal weights, M(l) = 4 + 40 max(0, l - 1/5) on [0, 2/5]. (b) One resource, weights 1, 2, 4.

**fig02_chain.** Chain of Example 4.1 (Figure 2 of the article; 8 leaves, 5 nested prefix resources, 8 distinct weights): the exact frontier has 19 interior breakpoints, more than n + m = 13, so the linear equal-weight count does not extend to arbitrary weights. (a) M(l) with breakpoints; (b) its slope, nondecreasing (M is convex).

**fig03_balanced.** Doubling family of Theorem 4.3 (Figure 3 of the article; perfect binary trees, n distinct weights): exact breakpoint counts K and the breakpoints with l <= 1/2 against the lower bound (n/2) log2 n and the upper bounds n + sum_v r_v (Theorem 4.1) and m + n(5 log2 n + 4) (Theorem 4.2). The count in (0, 1/2] equals the lower bound for every n, so the worst case is Theta(n log n).

**fig04_rcopies.** Scaled-copies family of Lemma 4.1 and Proposition 4.1 (Figure 4 of the article; dependence on the number r of distinct weights, separate from the Theta(n log n) family of fig03): n/q copies of the q-leaf balanced instance reusing the same q = r weights under a non-binding perfect binary tree; the demands of copy c are scaled by s_c in [1, 5/4) so that the knot sets of the copies are disjoint and lie inside the common domain (Lemma 4.1). n = 16-4096, up to 256 copies, log-log axes. (a) The protected count equals (n/2) log2 r in every instance; (b) K stays below n(log2 r + 2); hence Theta(n log(1 + r)) in this class.

**fig05_random_bounds.** Random instances with binding capacities (Section 7.3; four tree shapes, n = 4-32, r in {1, 3, n}, 10 per cell): exact breakpoint count K against the resource-specific bound n + sum_v r_v (dashed: y = x). No instance exceeds the bound.

**fig06_infofree.** Rolling horizon without new information (Proposition 6.1; truth = forecast, exact execution): total revision of the plan per season as a share of its volume. MM re-optimises the global floor and revises the plan in many seasons; PL and the safe RH-LR rule keep the plan (values at numerical zero).

**fig07_shocks.** Preliminary study, not reported in the article: rolling horizon with one persistent shock per season (paired seasons, same initial plan, budget 10% of the initial plan volume per update). (a) Total plan revision; (b) realized guarantee below the Oracle that knows the shock in advance. B0 static repair, B1 re-optimisation (PL), B1-MM ablation, B2 budgeted MM, RH-LR safe rule.

**fig08_tail_share.** Who bears a pure repair (l = 0) on irrigation-like lossy trees (Theorem 5.2, Section 7.4). Tail users are the ceil(n/4) users with the largest loss factor g. (a) With the net-volume metric the tail share of the source-equivalent volume removed from the plan against their share of the plan; (b) with the source-equivalent metric the optimum is not unique: vertical bars give the attainable range of the tail share over all optimal repairs.

**fig09_scaling.** Wall time (median of up to five repeats; Section 7.3) of the complete exact frontier against n for four tree shapes and r distinct weights. Times are machine dependent (see results/environment.json).

**fig10_e09_revisions.** Rolling-horizon irrigation study (Figure 5 of the article, Section 7.5; 16 ten-day periods, 1-3 shocks per season, budget 10% of the initial plan volume per update): total plan revision per season as a share of the initial plan, by policy. Columns: 20, 80 and 200 users; rows: variant A (one terminal per user) and variant B (two or three terminals per user). RH-LR-D is the exploratory variant whose budget is added to the mandatory repair.

**fig11_e09_paired.** Paired differences between policies over the same seasons: median (marker) and bootstrap 95% interval of the median (line; 2000 resamples of seasons), for total revision, realized floor and seasonal satisfaction S, per size and network variant.
