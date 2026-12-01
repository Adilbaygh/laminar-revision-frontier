"""Rolling-horizon (RH) revision of a seasonal max-min plan: hierarchies MM and PL, the safe
RH-LR rule (Section 6 of the article), baselines B0-B2 and an Oracle (small seasons of e06, e07).

LP stages are solved with SciPy/HiGHS (float). The RH-LR rule evaluates the exact
laminar frontier M_k and its inverse Lambda_k (frontier.py) on the remaining horizon.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from . import frontier as fr
from .laminar import LaminarInstance, Node

Q = Fraction


def tol(v):
    return 1e-7 * max(1.0, abs(v))


class LPError(RuntimeError):
    pass


def _lp(c, A, b, bounds):
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if res.status != 0:
        raise LPError(f"LP status {res.status}: {res.message}")
    return res


def floatify(data):
    return {"m": data["m"], "n": data["n"], "branches": data["branches"],
            "d": np.array([[float(v) for v in row] for row in data["d"]]),
            "Cb": np.array([[float(v) for v in row] for row in data["Cb"]]),
            "W": np.array([float(v) for v in data["W"]]),
            "Q": None if data["Q"] is None else float(data["Q"])}


class RHModel:
    """LP data at decision k for periods k..m-1; the executed history hx (k x n) is frozen.

    Variables: x (T n), lambda (T), t, Omega terms, u (T n, when an old plan p exists).
    """

    def __init__(self, data, k, hx, p):
        self.data, self.k, self.hx, self.p = data, k, hx, p
        m, n = data["m"], data["n"]
        self.T, self.n = m - k, n
        self.nx = self.T * n
        self.om_terms = [(jj, i) for jj in range(self.T) if k + jj >= 1 for i in range(n)]
        self.nom = len(self.om_terms)
        self.nu = self.nx if p is not None else 0
        self.olam = self.nx
        self.ot = self.olam + self.T
        self.oom = self.ot + 1
        self.ou = self.oom + self.nom
        self.nv = self.ou + self.nu
        self._build()

    def xi(self, jj, i):
        return jj * self.n + i

    def _build(self):
        D, k, T, n = self.data, self.k, self.T, self.n
        d = D["d"]
        rows, rhs = [], []
        new = lambda: np.zeros(self.nv)
        for jj in range(T):
            j = k + jj
            for b, br in enumerate(D["branches"]):
                r = new(); r[[self.xi(jj, i) for i in br]] = 1.0; rows.append(r); rhs.append(D["Cb"][j, b])
            r = new(); r[[self.xi(jj, i) for i in range(n)]] = 1.0; rows.append(r); rhs.append(D["W"][j])
        if D["Q"] is not None:
            r = new(); r[:self.nx] = 1.0; rows.append(r); rhs.append(D["Q"] - float(self.hx.sum()))
        for jj in range(T):                                   # lambda_jj <= x_ji / d_ji
            for i in range(n):
                r = new(); r[self.olam + jj] = 1.0; r[self.xi(jj, i)] = -1.0 / d[k + jj, i]
                rows.append(r); rhs.append(0.0)
        for q, (jj, i) in enumerate(self.om_terms):          # Omega >= |r_j - r_{j-1}|
            j = k + jj
            for s in (1.0, -1.0):
                r = new(); const = 0.0
                r[self.xi(jj, i)] += s / d[j, i]
                if jj >= 1:
                    r[self.xi(jj - 1, i)] -= s / d[j - 1, i]
                else:
                    const = -s * self.hx[j - 1, i] / d[j - 1, i]
                r[self.oom + q] = -1.0
                rows.append(r); rhs.append(-const)
        if self.p is not None:                               # u >= |x - p|
            pf = self.p.ravel()
            for a in range(self.nx):
                for s in (1.0, -1.0):
                    r = new(); r[a] = s; r[self.ou + a] = -1.0; rows.append(r); rhs.append(s * pf[a])
        self.A, self.b = np.array(rows), np.array(rhs)

    def solve(self, obj, lam_lb=None, t_rows=(), vol_min=None, om_max=None, budget=None):
        A, b = [self.A], [self.b]
        for jj in t_rows:
            r = np.zeros(self.nv); r[self.ot] = 1.0; r[self.olam + jj] = -1.0; A.append(r[None]); b.append([0.0])
        if vol_min is not None:
            r = np.zeros(self.nv); r[:self.nx] = -1.0; A.append(r[None]); b.append([-vol_min])
        if om_max is not None:
            r = np.zeros(self.nv); r[self.oom:self.oom + self.nom] = 1.0; A.append(r[None]); b.append([om_max])
        if budget is not None:
            if self.p is None:
                raise ValueError("a revision budget needs an old plan")
            r = np.zeros(self.nv); r[self.ou:self.ou + self.nu] = 1.0; A.append(r[None]); b.append([budget])
        A = np.vstack(A)
        b = np.concatenate([np.atleast_1d(np.asarray(v, float)) for v in b])
        U = self.data["d"][self.k:].ravel()
        lb = np.zeros(self.T) if lam_lb is None else lam_lb
        bounds = [(0, U[a]) for a in range(self.nx)] + [(lb[jj], 1.0) for jj in range(self.T)] + [(0, 1.0)]
        bounds += [(0, None)] * (self.nom + self.nu)
        c = np.zeros(self.nv)
        kind = obj[0]
        if kind == "max_t":
            c[self.ot] = -1
        elif kind == "max_lam":
            c[self.olam + obj[1]] = -1
        elif kind == "max_vol":
            c[:self.nx] = -1
        elif kind == "min_om":
            c[self.oom:self.oom + self.nom] = 1
        elif kind == "min_D":
            c[self.ou:self.ou + self.nu] = 1
        else:
            raise ValueError(kind)
        return _lp(c, A, b, bounds)


def _retry(fn):
    """Re-solve with a 10x / 100x looser fixing tolerance when a fixed-optimum stage turns
    numerically infeasible; the number of retries is returned for the log."""
    for attempt, f in enumerate((1.0, 10.0, 100.0)):
        try:
            return fn(f), attempt
        except LPError:
            continue
    raise LPError("stage infeasible even with relaxed tolerance")


def leximin_period_floors(M: RHModel, budget=None):
    """Leximin of the period floors lambda_j (PL stage 1)."""
    T = M.T
    fixed = np.full(T, np.nan)
    free = list(range(T))
    n_lp = 0
    while free:
        lam_lb = np.where(np.isnan(fixed), 0.0, fixed)
        r = M.solve(("max_t",), lam_lb=lam_lb, t_rows=free, budget=budget); n_lp += 1
        ts = r.x[M.ot]
        lb2 = lam_lb.copy()
        for jj in free:
            lb2[jj] = max(0.0, ts - tol(ts))
        newly = []
        for jj in free:
            r2 = M.solve(("max_lam", jj), lam_lb=lb2, budget=budget); n_lp += 1
            if r2.x[M.olam + jj] <= ts + 1e-7:
                newly.append(jj)
        if not newly:
            newly = [free[0]]
        for jj in newly:
            fixed[jj] = max(0.0, ts - tol(ts))
        free = [jj for jj in free if jj not in newly]
    return fixed, n_lp


def solve_hierarchy(data, k, hx, p, kind, budget=None, lam_fixed=None, log=None):
    """kind: 'MM' (global floor), 'PL' (period-floor leximin) or 'FIXED' (floor = lam_fixed);
    then max volume, min Omega, min D, every stage under the optional revision budget."""
    M = RHModel(data, k, hx, p)
    bud = None if budget is None else budget + tol(budget)
    if kind == "MM":
        r = M.solve(("max_t",), t_rows=range(M.T), budget=bud)
        ts = r.x[M.ot]
        lam_lb = np.full(M.T, max(0.0, ts - tol(ts)))
    elif kind == "PL":
        lam_lb, _ = leximin_period_floors(M, budget=bud)
    elif kind == "FIXED":
        lam_lb = np.full(M.T, max(0.0, lam_fixed - tol(lam_fixed)))
    else:
        raise ValueError(kind)
    r = M.solve(("max_vol",), lam_lb=lam_lb, budget=bud)
    V = -r.fun
    r, a1 = _retry(lambda f: M.solve(("min_om",), lam_lb=lam_lb, vol_min=V - f * tol(V), budget=bud))
    Om = r.fun
    a2 = 0
    if p is not None:
        r, a2 = _retry(lambda f: M.solve(("min_D",), lam_lb=lam_lb, vol_min=V - f * tol(V),
                                         om_max=Om + f * tol(Om), budget=bud))
    if log is not None:
        log["retries"] = log.get("retries", 0) + a1 + a2
    return r.x[:M.nx].reshape(M.T, M.n)


# ---------------------------------------------------------------------- exact frontier on the remaining horizon
def remaining_instance(data_q, k, hx, p):
    """Laminar instance of the remaining horizon: season quota -> periods -> branches -> users.

    data_q holds Fractions; hx and p are float arrays converted exactly (Fraction(float))."""
    m, n = data_q["m"], data_q["n"]
    T = m - k
    d, U, pp = [], [], []
    for jj in range(T):
        for i in range(n):
            d.append(data_q["d"][k + jj][i])
            U.append(data_q["d"][k + jj][i])
            pp.append(max(Q(0), Q(float(p[jj, i]))))
    nodes, period_refs = [], []
    for jj in range(T):
        j = k + jj
        branch_refs = []
        for b, br in enumerate(data_q["branches"]):
            idx = frozenset(jj * n + i for i in br)
            nodes.append(Node(tuple(("leaf", jj * n + i) for i in br), idx, data_q["Cb"][j][b]))
            branch_refs.append(len(nodes) - 1)
        idx = frozenset(range(jj * n, (jj + 1) * n))
        nodes.append(Node(tuple(("node", r) for r in branch_refs), idx, data_q["W"][j]))
        period_refs.append(len(nodes) - 1)
    cap = None
    if data_q["Q"] is not None:
        used = sum((Q(float(v)) for v in hx.ravel()), Q(0))
        cap = max(Q(0), data_q["Q"] - used)
    nodes.append(Node(tuple(("node", r) for r in period_refs), frozenset(range(T * n)), cap))
    return LaminarInstance(d, U, pp, [1] * (T * n), nodes, name=f"rh_k{k}")


def realized_floor(hx, d_true):
    d = np.array([[float(v) for v in row] for row in d_true])
    mask = d > 0
    return float((hx[mask] / d[mask]).min())


def plan_floor(x, d):
    return float((x / d).min())


# ---------------------------------------------------------------------- policies
def _static_repair(F, k, hx, pk):
    """B0: keep the old plan for period k if feasible, else minimal-deviation repair of period k only."""
    n = F["n"]
    d = F["d"][k]
    caps_ok = all(pk[br].sum() <= F["Cb"][k, b] + 1e-9 for b, br in enumerate(F["branches"]))
    caps_ok &= pk.sum() <= F["W"][k] + 1e-9
    rem = None if F["Q"] is None else F["Q"] - float(hx.sum())
    if rem is not None:
        caps_ok &= pk.sum() <= rem + 1e-9
    caps_ok &= bool(np.all(pk <= d + 1e-9))
    if caps_ok:
        return pk.copy()
    rows, rhs = [], []
    for b, br in enumerate(F["branches"]):
        r = np.zeros(2 * n); r[br] = 1.0; rows.append(r); rhs.append(F["Cb"][k, b])
    r = np.zeros(2 * n); r[:n] = 1.0; rows.append(r); rhs.append(F["W"][k])
    if rem is not None:
        r = np.zeros(2 * n); r[:n] = 1.0; rows.append(r); rhs.append(max(0.0, rem))
    I = np.eye(n)
    A = np.vstack([np.array(rows), np.hstack([I, -I]), np.hstack([-I, -I])])
    b = np.concatenate([rhs, pk, -pk])
    c = np.concatenate([np.zeros(n), np.ones(n)])
    res = _lp(c, A, b, [(0, d[i]) for i in range(n)] + [(0, None)] * n)
    return res.x[:n]


def run_policy(data_true, data_nominal, shock_period, policy, budget_frac=None, plan0=None, lam_ref=None):
    """Simulate one season. Forecast at k equals the nominal data before the shock period and the
    true data from it on (the shock is revealed at k = shock_period). Execution is exact.

    policy in {'B0', 'B1', 'B1-MM', 'B2', 'RH-LR', 'MM', 'PL'}; 'MM'/'PL' re-solve that hierarchy
    without a budget (information-free studies). Returns a dict of metrics.
    """
    m, n = data_true["m"], data_true["n"]
    Ft, Fn = floatify(data_true), floatify(data_nominal)
    hx = np.zeros((0, n))
    log = {"retries": 0, "fallbacks": 0, "lp_errors": 0}
    revisions = np.zeros(m)
    budget = None
    lam_old = None
    prev = None
    targets = []
    for k in range(m):
        revealed = shock_period is not None and k >= shock_period
        Fk = Ft if revealed or shock_period is None else Fn
        Dk = data_true if revealed or shock_period is None else data_nominal
        if k == 0:
            x = plan0.copy()
            if budget_frac is not None:
                budget = budget_frac * float(plan0.sum())
            lam_old = Q(lam_ref) if lam_ref is not None else None
        else:
            p = prev[1:]
            if policy == "B0":
                xk = _static_repair(Fk, k, hx, p[0])
                x = p.copy()
                x[0] = xk
            elif policy in ("B1", "PL"):
                x = solve_hierarchy(Fk, k, hx, p, "PL", log=log)
            elif policy in ("B1-MM", "MM"):
                x = solve_hierarchy(Fk, k, hx, p, "MM", log=log)
            elif policy == "B2":
                # same external budget; if it is below the mandatory repair B_min = M_k(0), the open
                # fallback raises it to B_min (logged), as for RH-LR
                inst = remaining_instance(Dk, k, hx, p)
                bmin = fr.weighted_frontier(inst).value(0)
                bk = budget
                if budget is not None and Q(budget) < bmin:
                    log["fallbacks"] += 1
                    bk = float(bmin)
                x = solve_hierarchy(Fk, k, hx, p, "MM", budget=bk, log=log)
            elif policy == "RH-LR":
                # safe rule (Section 6): B_min = M_k(0); lam_cap = Lambda_k(B_max); target = min(lam_old, lam_cap); B = M_k(target)
                inst = remaining_instance(Dk, k, hx, p)
                front = fr.weighted_frontier(inst)
                bmin = front.value(0)
                bk = None if budget is None else Q(budget)
                if bk is not None and bk < bmin:
                    log["fallbacks"] += 1          # infeasible_revision_budget -> open fallback bk = B_min
                    bk = bmin
                cap = front.lmax if bk is None else front.inverse(bk)
                target = min(lam_old, cap) if lam_old is not None else cap
                B = front.value(target)
                targets.append(float(target))
                x = solve_hierarchy(Fk, k, hx, p, "FIXED", budget=float(B), lam_fixed=float(target), log=log)
                lam_old = target
            else:
                raise ValueError(policy)
            x = np.maximum(x, 0.0)
            revisions[k] = float(np.abs(x - p).sum())
        hx = np.vstack([hx, x[0]])
        prev = x
    return {"hx": hx, "revisions": revisions, "log": log, "targets": targets}


def initial_plan(data, kind="PL"):
    F = floatify(data)
    x = solve_hierarchy(F, 0, np.zeros((0, data["n"])), None, kind)
    return np.maximum(x, 0.0)
