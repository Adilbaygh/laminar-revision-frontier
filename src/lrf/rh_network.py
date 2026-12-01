"""Rolling-horizon revision on the irrigation network of Section 7.5 (rule of Section 6) with a sparse LP.

Variables per remaining period: link flows z, user deliveries x (= sum of the user's link flows),
period floors lambda, a global floor t, time-variation terms Omega and deviations u = |x - p|.
Hierarchies: MM (global floor), PL (leximin of period floors; blocked periods from LP duals),
ALL (global floor that also counts the realised history), FIXED (given floor). Policies: B0, B1
(PL), B1-MM, B1-ALL, B2 (MM under the external budget), RH-LR (safe rule of Section 6; frontier values by LP,
or by the exact laminar frontier in the single-terminal variant) and the Oracle.
"""
from __future__ import annotations

import time
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack

from . import frontier as fr
from . import irrigation as IR

Q = Fraction


def tol(v):
    return 1e-7 * max(1.0, abs(v))


def vtol(v):
    """Volume tolerance of the lexicographic stages. Omega reacts strongly to the volume level (in a
    development check 10^-7 relative volume slack let the Omega stage lower Omega by ~0.1 and forced
    spurious revisions), so later stages keep the volume optimum to 10^-12 relative; retries relax it."""
    return 1e-12 * max(1.0, abs(v))


class LPError(RuntimeError):
    pass


class Counter:
    def __init__(self):
        self.lps = 0
        self.seconds = 0.0
        self.retries = 0
        self.kept = 0


class NetModel:
    """LP of the remaining horizon k..m-1 under the forecast F (float view) at decision k."""

    def __init__(self, F, k, hist_x, hist_z, p_x, counter, p_z=None):
        self.F, self.k, self.ctr = F, k, counter
        self.p_z = p_z
        m, n, L = F["m"], F["n"], F["L"]
        self.T, self.n, self.L = m - k, n, L
        T = self.T
        serv = IR.serviceable(F)
        self.serv = serv[k:]
        self.p = p_x
        self.oz = 0
        self.ox = T * L
        self.olam = self.ox + T * n
        self.ot = self.olam + T
        om_pairs = []
        for jj in range(T):
            j = k + jj
            for f in range(n):
                if not serv[j, f]:
                    continue
                if jj >= 1 and serv[j - 1, f]:
                    om_pairs.append((jj, f, False))
                elif jj == 0 and j >= 1 and serv[j - 1, f]:
                    om_pairs.append((jj, f, True))
        self.om_pairs = om_pairs
        self.oom = self.ot + 1
        self.ou = self.oom + len(om_pairs)
        self.nu = T * n if p_x is not None else 0
        self.nv = self.ou + self.nu
        self.hist_x = hist_x
        self.src_used = float((hist_z * F["beta"][None, :]).sum()) if hist_z.size else 0.0
        self._build()

    def zi(self, jj, l):
        return self.oz + jj * self.L + l

    def xi(self, jj, f):
        return self.ox + jj * self.n + f

    def _build(self):
        F, k, T, n, L = self.F, self.k, self.T, self.n, self.L
        R, Cc, V, b = [], [], [], []
        r = 0

        def row(cols, vals, rhs):
            nonlocal r
            R.extend([r] * len(cols))
            Cc.extend(cols)
            V.extend(vals)
            b.append(rhs)
            r += 1

        beta, tau = F["beta"], F["tau"]
        for jj in range(T):
            j = k + jj
            base = self.oz + jj * L
            row(list(base + np.arange(L)), list(beta), F["W"][j])
            for v, cols, vals in F["edge_rows"]:
                c = F["C"][j, v]
                if np.isnan(c):
                    continue
                row(list(base + cols), list(vals), c)
            for t in range(F["n_terms"]):
                cols = np.where(F["link_term"] == t)[0]
                row(list(base + cols), list(tau[cols]), F["Tav"][j, t])
        row(list(self.oz + np.arange(T * L)), list(np.tile(beta, T)), F["W_season"] - self.src_used)
        self.cap_rows = r
        d = F["d"]
        for jj in range(T):                                  # lambda_jj - x_jf / d_jf <= 0
            j = k + jj
            for f in range(n):
                if self.serv[jj, f]:
                    row([self.olam + jj, self.xi(jj, f)], [1.0, -1.0 / d[j, f]], 0.0)
        for q, (jj, f, boundary) in enumerate(self.om_pairs):  # Omega >= |r_j - r_{j-1}|
            j = k + jj
            for s in (1.0, -1.0):
                if boundary:
                    const = s * self.hist_x[j - 1, f] / d[j - 1, f]
                    row([self.xi(jj, f), self.oom + q], [s / d[j, f], -1.0], const)
                else:
                    row([self.xi(jj, f), self.xi(jj - 1, f), self.oom + q],
                        [s / d[j, f], -s / d[j - 1, f], -1.0], 0.0)
        if self.p is not None:                               # u >= |x - p|
            pf = self.p.ravel()
            for a in range(T * n):
                for s in (1.0, -1.0):
                    row([self.ox + a, self.ou + a], [s, -1.0], s * pf[a])
        self.A = coo_matrix((V, (R, Cc)), shape=(r, self.nv)).tocsr()
        self.b = np.array(b, dtype=float)
        # equalities x_jf - sum_{l of f} z_jl = 0
        R2, C2, V2 = [], [], []
        rr = 0
        users = F["link_user"]
        for jj in range(T):
            for f in range(n):
                R2.append(rr); C2.append(self.xi(jj, f)); V2.append(1.0)
                for l in np.where(users == f)[0]:
                    R2.append(rr); C2.append(self.zi(jj, l)); V2.append(-1.0)
                rr += 1
        self.Aeq = coo_matrix((V2, (R2, C2)), shape=(rr, self.nv)).tocsr()
        self.beq = np.zeros(rr)
        act = F["active"][k:]
        zub = np.where(act.ravel(), np.inf, 0.0)
        xub = np.where(self.serv.ravel(), d[k:].ravel(), 0.0)
        self.zub, self.xub = zub, xub

    def solve(self, obj, lam_lb=None, t_rows=(), t_ub=1.0, vol_min=None, om_max=None, budget=None):
        extra_R, extra_C, extra_V, extra_b = [], [], [], []
        r = 0
        for jj in t_rows:
            extra_R += [r, r]; extra_C += [self.ot, self.olam + jj]; extra_V += [1.0, -1.0]; extra_b.append(0.0); r += 1
        n_t = r
        if vol_min is not None:
            cols = list(range(self.ox, self.ox + self.T * self.n))
            extra_R += [r] * len(cols); extra_C += cols; extra_V += [-1.0] * len(cols); extra_b.append(-vol_min); r += 1
        if om_max is not None and self.om_pairs:
            cols = list(range(self.oom, self.oom + len(self.om_pairs)))
            extra_R += [r] * len(cols); extra_C += cols; extra_V += [1.0] * len(cols); extra_b.append(om_max); r += 1
        if budget is not None:
            if self.p is None:
                raise ValueError("budget needs an old plan")
            cols = list(range(self.ou, self.ou + self.nu))
            extra_R += [r] * len(cols); extra_C += cols; extra_V += [1.0] * len(cols); extra_b.append(budget); r += 1
        A = self.A
        b = self.b
        if r:
            E = coo_matrix((extra_V, (extra_R, extra_C)), shape=(r, self.nv)).tocsr()
            A = vstack([self.A, E], format="csr")
            b = np.concatenate([self.b, extra_b])
        lb = np.zeros(self.T) if lam_lb is None else np.asarray(lam_lb, float)
        bounds = ([(0, u) for u in self.zub] + [(0, u) for u in self.xub] +
                  [(lb[jj], 1.0) for jj in range(self.T)] + [(0, t_ub)] +
                  [(0, None)] * (len(self.om_pairs) + self.nu))
        c = np.zeros(self.nv)
        kind = obj[0]
        if kind == "max_t":
            c[self.ot] = -1
        elif kind == "max_lam":
            c[self.olam + obj[1]] = -1
        elif kind == "max_vol":
            c[self.ox:self.ox + self.T * self.n] = -1
        elif kind == "min_om":
            c[self.oom:self.oom + len(self.om_pairs)] = 1
        elif kind == "min_D":
            c[self.ou:self.ou + self.nu] = 1
        else:
            raise ValueError(kind)
        t0 = time.perf_counter()
        res = linprog(c, A_ub=A, b_ub=b, A_eq=self.Aeq, b_eq=self.beq, bounds=bounds, method="highs",
                      options={"time_limit": 600.0})
        self.ctr.lps += 1
        self.ctr.seconds += time.perf_counter() - t0
        if res.status != 0:
            raise LPError(f"LP status {res.status}: {res.message}")
        res.t_marg = None
        if n_t:
            res.t_marg = -np.asarray(res.ineqlin.marginals[self.A.shape[0]:self.A.shape[0] + n_t])
        return res

    def omega(self, x):
        d = self.F["d"]
        tot = 0.0
        for jj, f, boundary in self.om_pairs:
            j = self.k + jj
            prev = self.hist_x[j - 1, f] if boundary else x[jj - 1, f]
            tot += abs(x[jj, f] / d[j, f] - prev / d[j - 1, f])
        return tot

    def keeps_old_plan(self, lam_lb, V, Om, slack=10.0):
        """True if the old plan is feasible and optimal for stages 1-3 within `slack` times the stage
        tolerance; it is then kept, so that LP round-off is not reported as a plan revision."""
        if self.p is None or self.p_z is None:
            return False
        T, n, L = self.T, self.n, self.L
        vec = np.zeros(self.nv)
        vec[self.oz:self.oz + T * L] = self.p_z.ravel()
        vec[self.ox:self.ox + T * n] = self.p.ravel()
        act = self.A[:self.cap_rows] @ vec
        cap = self.b[:self.cap_rows]
        if np.any(act - cap > 1e-9 * np.maximum(1.0, np.abs(cap))):
            return False
        if np.any(self.p_z.ravel() > self.zub + 1e-9) or np.any(self.p.ravel() > self.xub * (1 + 1e-9) + 1e-9):
            return False
        d = self.F["d"][self.k:]
        for jj in range(T):
            serv = self.serv[jj]
            if serv.any() and float((self.p[jj][serv] / d[jj][serv]).min()) < lam_lb[jj] - 1e-8:
                return False
        if float(self.p.sum()) < V - max(slack * vtol(V), 1e-9 * max(1.0, abs(V))):
            return False
        if self.om_pairs and self.omega(self.p) > Om + slack * tol(Om):
            return False
        return True

    def plan(self, res):
        z = res.x[self.oz:self.oz + self.T * self.L].reshape(self.T, self.L)
        x = res.x[self.ox:self.ox + self.T * self.n].reshape(self.T, self.n)
        return np.maximum(x, 0.0), np.maximum(z, 0.0)


def _retry(ctr, fn, factors=(1.0, 10.0, 100.0)):
    for attempt, f in enumerate(factors):
        try:
            out = fn(f)
            ctr.retries += attempt
            return out
        except LPError:
            continue
    raise LPError("stage infeasible even with relaxed tolerance")


def _individually_blocked(M, lam_lb, free, ts, candidates, budget):
    """Periods in `candidates` that cannot exceed ts while every free period keeps at least ts.
    The other floors are held at ts exactly: relaxing them by the fixing tolerance frees a little of
    the shared seasonal limit and made blocked periods look free by ~10^-6 (development check)."""
    out = []
    for jj in candidates:
        lb2 = lam_lb.copy()
        for i in free:
            lb2[i] = ts
        try:
            val = M.solve(("max_lam", jj), lam_lb=lb2, budget=budget).x[M.olam + jj]
        except LPError:
            for i in free:
                lb2[i] = max(0.0, ts - tol(ts))
            val = M.solve(("max_lam", jj), lam_lb=lb2, budget=budget).x[M.olam + jj]
        if val <= ts + 1e-7:
            out.append(jj)
    return out


def leximin(M: NetModel, budget=None, check=False):
    """Leximin of the period floors. Each round maximises the common floor of the free periods; the
    periods whose constraint t <= lambda_j has a dual multiplier >= 1e-4 are blocked (fixed); tiny
    positive multipliers are verified by an individual LP. When the multipliers carry no information
    (t at a bound), every free period is tested individually. check=True verifies every round."""
    T = M.T
    fixed = np.full(T, np.nan)
    free = list(range(T))
    while free:
        lam_lb = np.where(np.isnan(fixed), 0.0, fixed)
        res = M.solve(("max_t",), lam_lb=lam_lb, t_rows=free, budget=budget)
        ts = float(res.x[M.ot])
        mu = res.t_marg
        informative = mu is not None and mu.sum() >= 0.5
        blocked = [j for j, v in zip(free, mu) if v >= 1e-4] if informative else []
        if informative:
            unsure = [j for j, v in zip(free, mu) if 1e-9 < v < 1e-4]
            if unsure:
                blocked += _individually_blocked(M, lam_lb, free, ts, unsure, budget)
        if check or not informative or not blocked:
            tested = _individually_blocked(M, lam_lb, free, ts, free, budget)
            if check and blocked and not set(blocked) <= set(tested):
                raise AssertionError("dual test blocked a free period")
            if not informative or not blocked:
                blocked = tested or [free[0]]
        for jj in blocked:
            fixed[jj] = max(0.0, ts - tol(ts))
        free = [jj for jj in free if jj not in blocked]
    return fixed


def hierarchy(M: NetModel, kind, budget=None, lam_fixed=None, t_ub=1.0):
    """Stage 1 (floors) -> max volume -> min Omega -> min D, all under the optional revision budget.
    The budget gets a relative slack of 10^-6 (retried with 10^-5 and 10^-4 if HiGHS reports the
    budgeted stage infeasible, which happens when B itself came from an LP at its tolerance)."""
    factors = (10.0,) if budget is None else (10.0, 100.0, 1000.0)
    for attempt, f in enumerate(factors):
        bud = None if budget is None else budget + f * tol(budget)
        try:
            out = _hierarchy(M, kind, bud, lam_fixed, t_ub)
            M.ctr.retries += attempt
            return out
        except LPError:
            if attempt == len(factors) - 1:
                raise


def _hierarchy(M: NetModel, kind, bud, lam_fixed, t_ub):
    if kind in ("MM", "ALL"):
        res = M.solve(("max_t",), t_rows=range(M.T), t_ub=t_ub, budget=bud)
        ts = float(res.x[M.ot])
        lam_lb = np.full(M.T, max(0.0, ts - tol(ts)))
    elif kind == "PL":
        lam_lb = leximin(M, budget=bud)
    elif kind == "FIXED":
        lam_lb = np.full(M.T, max(0.0, lam_fixed - tol(lam_fixed)))
    else:
        raise ValueError(kind)
    res = M.solve(("max_vol",), lam_lb=lam_lb, budget=bud)
    V = -res.fun
    res = _retry(M.ctr, lambda f: M.solve(("min_om",), lam_lb=lam_lb, vol_min=V - f * vtol(V), budget=bud),
                 factors=(1.0, 1e2, 1e4, 1e5))
    if M.p is not None:
        Om = res.fun
        if M.keeps_old_plan(lam_lb, V, Om):
            M.ctr.kept += 1
            return M.p.copy(), M.p_z.copy()
        res = _retry(M.ctr, lambda f: M.solve(("min_D",), lam_lb=lam_lb, vol_min=V - f * vtol(V),
                                              om_max=Om + f * tol(Om), budget=bud),
                     factors=(1.0, 1e2, 1e4, 1e5))
    return M.plan(res)


# ---------------------------------------------------------------------- frontier values for RH-LR
def lp_frontier_values(M: NetModel, bk, lam_old, target_override=None, discretionary=False):
    """B_min = M(0), lam_cap = Lambda(bk), target = min(lam_old, lam_cap), B = M(target) and the
    budget-free maximum lam_free, all by LP. With target_override, B is evaluated at that target
    exactly (used to compare with the exact frontier at the same point)."""
    bmin = M.solve(("min_D",)).fun
    if bk is None:
        bk_eff = None
    else:
        bk_eff = bmin + bk if discretionary else max(bk, bmin)
    lam_free = float(M.solve(("max_t",), t_rows=range(M.T)).x[M.ot])
    cap_slack = False
    if bk_eff is None:
        cap = lam_free
    else:
        try:                                    # the same budget as the exact frontier uses
            cap = float(M.solve(("max_t",), t_rows=range(M.T), budget=bk_eff).x[M.ot])
        except LPError:                         # budget = B_min exactly can be infeasible by round-off
            cap_slack = True
            cap = float(M.solve(("max_t",), t_rows=range(M.T), budget=bk_eff + tol(bk_eff)).x[M.ot])
    target = cap if lam_old is None else min(lam_old, cap)
    if target_override is None:
        B = M.solve(("min_D",), lam_lb=np.full(M.T, max(0.0, target - tol(target)))).fun
    else:
        try:
            B = M.solve(("min_D",), lam_lb=np.full(M.T, target_override)).fun
        except LPError:
            B = M.solve(("min_D",), lam_lb=np.full(M.T, max(0.0, target_override - 1e-12))).fun
    return {"bmin": bmin, "fallback": bk is not None and not discretionary and bk < bmin, "cap": cap,
            "target": target, "B": B, "lam_free": lam_free, "cap_slack": cap_slack}


def exact_frontier_values(data_k, k, src_used_q, p_x, bk, lam_old, scale, discretionary=False):
    """The same values from the exact laminar frontier (single-terminal variant). Inputs in LP units
    (volume / scale) are converted exactly to m3; outputs are returned in LP units."""
    t0 = time.perf_counter()
    inst = IR.laminar_remaining(data_k, k, src_used_q * scale, p_x * scale)
    front = fr.weighted_frontier(inst)
    bmin = front.value(0) / scale
    bkq = None if bk is None else Q(bk)
    fallback = bkq is not None and not discretionary and bkq < bmin
    if bkq is not None:
        bkq = bmin + bkq if discretionary else max(bkq, bmin)
    cap = front.lmax if bkq is None else front.inverse(bkq * scale)
    target = cap if lam_old is None else min(Q(lam_old), cap)
    return {"bmin": float(bmin), "fallback": fallback, "cap": float(cap), "target": float(target),
            "B": float(front.value(target) / scale), "seconds": time.perf_counter() - t0,
            "knots": front.interior_breakpoints, "leaves": inst.n}


# ---------------------------------------------------------------------- B0 static repair
def static_repair(F, k, hist_z, p_x_k, p_z_k, ctr):
    """Keep the old plan of period k if feasible under F, else minimal-deviation repair of period k."""
    n, L = F["n"], F["L"]
    serv = IR.serviceable(F)[k]
    src_rem = F["W_season"] - (float((hist_z * F["beta"][None, :]).sum()) if hist_z.size else 0.0)
    if period_violation(F, k, p_x_k, p_z_k, src_rem) <= 1e-9:
        return p_x_k.copy(), p_z_k.copy()
    R, Cc, V, b = [], [], [], []
    r = 0

    def row(cols, vals, rhs):
        nonlocal r
        R.extend([r] * len(cols)); Cc.extend(cols); V.extend(vals); b.append(rhs); r += 1

    beta, tau = F["beta"], F["tau"]
    row(list(range(L)), list(beta), min(F["W"][k], src_rem))
    for v, cols, vals in F["edge_rows"]:
        c = F["C"][k, v]
        if not np.isnan(c):
            row(list(cols), list(vals), c)
    for t in range(F["n_terms"]):
        cols = np.where(F["link_term"] == t)[0]
        row(list(cols), list(tau[cols]), F["Tav"][k, t])
    ox, ou = L, L + n
    for f in range(n):
        row([ox + f, ou + f], [1.0, -1.0], p_x_k[f])
        row([ox + f, ou + f], [-1.0, -1.0], -p_x_k[f])
    nv = L + 2 * n
    A = coo_matrix((V, (R, Cc)), shape=(r, nv)).tocsr()
    R2, C2, V2 = [], [], []
    for f in range(n):
        R2.append(f); C2.append(ox + f); V2.append(1.0)
        for l in np.where(F["link_user"] == f)[0]:
            R2.append(f); C2.append(l); V2.append(-1.0)
    Aeq = coo_matrix((V2, (R2, C2)), shape=(n, nv)).tocsr()
    bounds = ([(0, np.inf if F["active"][k, l] else 0.0) for l in range(L)] +
              [(0, F["d"][k, f] if serv[f] else 0.0) for f in range(n)] + [(0, None)] * n)
    c = np.concatenate([np.zeros(L + n), np.ones(n)])
    t0 = time.perf_counter()
    res = linprog(c, A_ub=A, b_ub=np.array(b), A_eq=Aeq, b_eq=np.zeros(n), bounds=bounds, method="highs")
    ctr.lps += 1
    ctr.seconds += time.perf_counter() - t0
    if res.status != 0:
        raise LPError(f"static repair LP status {res.status}")
    return np.maximum(res.x[ox:ox + n], 0.0), np.maximum(res.x[:L], 0.0)


def period_violation(F, j, x, z, src_rem):
    """Largest relative violation of the period-j constraints (and the remaining seasonal limit)."""
    worst = 0.0

    def rel(act, cap):
        return (act - cap) / max(1.0, abs(cap))

    src = float(F["beta"] @ z)
    worst = max(worst, rel(src, F["W"][j]), rel(src, src_rem))
    for v, cols, vals in F["edge_rows"]:
        c = F["C"][j, v]
        if not np.isnan(c):
            worst = max(worst, rel(float(vals @ z[cols]), c))
    for t in range(F["n_terms"]):
        cols = np.where(F["link_term"] == t)[0]
        worst = max(worst, rel(float(F["tau"][cols] @ z[cols]), F["Tav"][j, t]))
    inactive = ~F["active"][j]
    if inactive.any():
        worst = max(worst, float(z[inactive].max()) / 1.0)
    serv = IR.serviceable(F)[j]
    xs = np.zeros(F["n"])
    np.add.at(xs, F["link_user"], z)
    worst = max(worst, float(np.abs(xs - x).max()) / max(1.0, float(np.abs(x).max())))
    over = np.where(serv, x - F["d"][j], x)
    worst = max(worst, float(over.max()) / max(1.0, float(F["d"][j].max())))
    return worst


# ---------------------------------------------------------------------- simulation
POLICIES = ("B0", "B1", "B1-MM", "B1-ALL", "B2", "RH-LR", "RH-LR-D")


def plan_floor(x, F, start=0):
    """Smallest delivery ratio of a plan x covering periods start..start+len(x)-1."""
    rows = slice(start, start + x.shape[0])
    serv = IR.serviceable(F)[rows]
    d = F["d"][rows]
    return float((x[serv] / d[serv]).min()) if serv.any() else 1.0


def run_policy(season_q, shocks, policy, plan0, lam_ref, budget_frac=0.10, exact=False, record=False):
    """Simulate one season. The forecast at decision k is the nominal data plus the shocks revealed at
    or before k; execution is exact (the executed period is always known at its decision)."""
    m, n = season_q["m"], season_q["n"]
    ctr = Counter()
    reveal = {sh["s"] for sh in shocks}
    cache = {}

    def data_at(k):
        key = sum(1 for sh in shocks if sh["s"] <= k)
        if key not in cache:
            dq = IR.apply_shocks(season_q, shocks, upto=k)
            cache[key] = (dq, IR.float_view(dq))
        return cache[key]

    truth_q = IR.apply_shocks(season_q, shocks)
    Ft = IR.float_view(truth_q)
    co = IR.coefficients(season_q)
    beta_q = co["beta"]
    hist_x = np.zeros((0, n))
    hist_z = np.zeros((0, len(season_q["links"])))
    x_plan, z_plan = plan0
    budget = budget_frac * float(plan0[0].sum())
    lam_old = lam_ref
    revisions = np.zeros(m)
    fallbacks = 0
    viol = 0.0
    frontier_log = []
    exact_seconds = 0.0
    plans = []
    for k in range(m):
        dq, F = data_at(k)
        if k > 0:
            p_x, p_z = x_plan[1:], z_plan[1:]
            if policy == "B0":
                xk, zk = static_repair(F, k, hist_z, p_x[0], p_z[0], ctr)
                x_new, z_new = p_x.copy(), p_z.copy()
                x_new[0], z_new[0] = xk, zk
            else:
                M = NetModel(F, k, hist_x, hist_z, p_x, ctr, p_z=p_z)
                if policy == "B1":
                    x_new, z_new = hierarchy(M, "PL")
                elif policy == "B1-MM":
                    x_new, z_new = hierarchy(M, "MM")
                elif policy == "B1-ALL":
                    past = plan_floor(hist_x, Ft, 0) if k > 0 else 1.0
                    x_new, z_new = hierarchy(M, "ALL", t_ub=min(1.0, past))
                elif policy == "B2":
                    bmin = M.solve(("min_D",)).fun
                    bk = budget
                    if bk < bmin:
                        fallbacks += 1
                        bk = bmin
                    x_new, z_new = hierarchy(M, "MM", budget=bk)
                elif policy in ("RH-LR", "RH-LR-D"):
                    disc = policy == "RH-LR-D"          # exploratory: budget on top of the mandatory repair
                    if exact and not disc:
                        src_q = sum((Q(float(hist_z[j, l])) * beta_q[l] for j in range(hist_z.shape[0])
                                     for l in range(hist_z.shape[1])), Q(0))
                        ev = exact_frontier_values(dq, k, src_q, p_x, budget, lam_old, F["scale"])
                        exact_seconds += ev["seconds"]
                        vals = lp_frontier_values(M, budget, lam_old, target_override=ev["target"])
                        entry = {"k": k, "lp": vals, "exact": ev}
                        use = ev
                    else:
                        vals = lp_frontier_values(M, budget, lam_old, discretionary=disc)
                        entry = {"k": k, "lp": vals}
                        use = vals
                    frontier_log.append(entry)
                    if use["fallback"]:
                        fallbacks += 1
                    x_new, z_new = hierarchy(M, "FIXED", budget=use["B"], lam_fixed=use["target"])
                    lam_old = use["target"]
                else:
                    raise ValueError(policy)
            revisions[k] = float(np.abs(x_new - p_x).sum())
            x_plan, z_plan = x_new, z_new
        src_rem = Ft["W_season"] - (float((hist_z * Ft["beta"][None, :]).sum()) if hist_z.size else 0.0)
        viol = max(viol, period_violation(Ft, k, x_plan[0], z_plan[0], src_rem))
        if record:
            plans.append(x_plan.copy())
        hist_x = np.vstack([hist_x, x_plan[0]])
        hist_z = np.vstack([hist_z, z_plan[0]])
    vol0 = float(plan0[0].sum())
    info_free = [k for k in range(1, m) if k not in reveal]
    serv = IR.serviceable(Ft)
    out = {
        "floor": plan_floor(hist_x, Ft),
        "S": float(hist_x[serv].sum() / Ft["d"][serv].sum()),
        "total_revision_rel": float(revisions.sum()) / vol0,
        "info_free_revision_rel": float(revisions[info_free].sum()) / vol0,
        "revision_at_reveal_rel": float(revisions[sorted(reveal)].sum()) / vol0,
        "fallbacks": fallbacks, "max_true_violation": viol,
        "source_use": float((hist_z * Ft["beta"][None, :]).sum()) / Ft["W_season"],
        "lp_count": ctr.lps, "lp_seconds": ctr.seconds, "lp_retries": ctr.retries, "plans_kept": ctr.kept,
        "exact_seconds": exact_seconds,
    }
    if policy in ("RH-LR", "RH-LR-D"):
        out["frontier_log"] = frontier_log
    if record:
        out["hist_x"] = hist_x
        out["plans"] = plans
    return out


def initial_plan(data_q, kind="PL"):
    F = IR.float_view(data_q)
    ctr = Counter()
    M = NetModel(F, 0, np.zeros((0, F["n"])), np.zeros((0, F["L"])), None, ctr)
    x, z = hierarchy(M, kind)
    return (x, z), ctr


def oracle(season_q, shocks):
    truth = IR.apply_shocks(season_q, shocks)
    (x, z), ctr = initial_plan(truth, "PL")
    Ft = IR.float_view(truth)
    serv = IR.serviceable(Ft)
    return {"floor": plan_floor(x, Ft), "S": float(x[serv].sum() / Ft["d"][serv].sum()),
            "lp_count": ctr.lps, "lp_seconds": ctr.seconds}


def leakage_check(season_q, shocks, alt_shocks, policy, plan0, lam_ref, budget_frac=0.10):
    """Executed decisions before the first reveal must not depend on the hidden truth."""
    first = min(sh["s"] for sh in shocks)
    a = run_policy(season_q, shocks, policy, plan0, lam_ref, budget_frac, record=True)
    b = run_policy(season_q, alt_shocks, policy, plan0, lam_ref, budget_frac, record=True)
    diff = float(np.abs(a["hist_x"][:first] - b["hist_x"][:first]).max())
    for k in range(first):
        diff = max(diff, float(np.abs(a["plans"][k] - b["plans"][k]).max()))
    return diff
