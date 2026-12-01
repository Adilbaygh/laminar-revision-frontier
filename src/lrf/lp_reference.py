"""Independent LP reference (SciPy/HiGHS): repair LP (2.2), budget LP for Lambda, dual LP, domain (2.3).

Rows are built from the instance data directly, without the recursion of
frontier.py, so agreement is an independent check. Results are floats.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, identity, vstack

from .laminar import LaminarInstance
from .pwl import as_q

OPTIONS = {"presolve": True}


def _incidence(inst: LaminarInstance):
    rows, cols, caps = [], [], []
    r = 0
    for v in inst.nodes:
        if v.C is None:
            continue
        for i in sorted(v.idx):
            rows.append(r)
            cols.append(i)
        caps.append(float(v.C))
        r += 1
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(r, inst.n)).tocsr()
    return A, np.array(caps, dtype=float)


def _result(res):
    return {"status": int(res.status), "message": str(res.message),
            "value": float(res.fun) if res.status == 0 else None,
            "x": res.x if res.status == 0 else None}


def solve_repair(inst: LaminarInstance, ell):
    """min sum w_i u_i  s.t.  u >= x - p, u >= p - x, l d <= x <= U, A x <= C   [(2.2) with (2.1)]."""
    ell = as_q(ell)
    n = inst.n
    A, caps = _incidence(inst)
    I = identity(n, format="csr")
    Z = csr_matrix((A.shape[0], n))
    A_ub = vstack([hstack([A, Z]), hstack([I, -I]), hstack([-I, -I])], format="csr")
    p = np.array([float(v) for v in inst.p])
    b_ub = np.concatenate([caps, p, -p])
    lb = [float(ell * inst.d[i]) for i in range(n)]       # exact product, then rounding
    ub = [float(v) for v in inst.U]
    bounds = [(lb[i], ub[i]) for i in range(n)] + [(0, None)] * n
    c = np.concatenate([np.zeros(n), np.array([float(v) for v in inst.w])])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs", options=OPTIONS)
    out = _result(res)
    if out["x"] is not None:
        x = out["x"][:n]
        viol = max(0.0, float(np.max(A @ x - caps)) if A.shape[0] else 0.0,
                   float(np.max(np.array(lb) - x)), float(np.max(x - np.array(ub))))
        out.update(x=x, max_violation=viol)
    return out


def solve_budget(inst: LaminarInstance, budget):
    """Lambda_LP(B) = max l  s.t.  sum w|x - p| <= B,  l d <= x <= U,  A x <= C,  0 <= l <= 1   [Lambda of (2.2)]."""
    n = inst.n
    A, caps = _incidence(inst)
    I = identity(n, format="csr")
    Z = csr_matrix((A.shape[0], n))
    zc = csr_matrix((A.shape[0], 1))
    d = csr_matrix(np.array([[float(v)] for v in inst.d]))
    w = csr_matrix(np.array([[float(v) for v in inst.w]]))
    A_ub = vstack([
        hstack([A, Z, zc]),
        hstack([I, -I, csr_matrix((n, 1))]),
        hstack([-I, -I, csr_matrix((n, 1))]),
        hstack([-I, csr_matrix((n, n)), d]),                 # l d_i - x_i <= 0
        hstack([csr_matrix((1, n)), w, csr_matrix((1, 1))]),  # sum w u <= B
    ], format="csr")
    p = np.array([float(v) for v in inst.p])
    b_ub = np.concatenate([caps, p, -p, np.zeros(n), [float(as_q(budget))]])
    bounds = [(0, float(v)) for v in inst.U] + [(0, None)] * n + [(0, 1)]
    c = np.zeros(2 * n + 1)
    c[-1] = -1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs", options=OPTIONS)
    out = _result(res)
    if res.status == 0:
        out["value"] = -float(res.fun)
    return out


def lmax_lp(inst: LaminarInstance):
    """max l  s.t.  l d <= x <= U,  A x <= C,  0 <= l <= 1 (independent check of (2.3))."""
    n = inst.n
    A, caps = _incidence(inst)
    d = csr_matrix(np.array([[float(v)] for v in inst.d]))
    A_ub = vstack([hstack([A, csr_matrix((A.shape[0], 1))]),
                   hstack([-identity(n, format="csr"), d])], format="csr")
    b_ub = np.concatenate([caps, np.zeros(n)])
    bounds = [(0, float(v)) for v in inst.U] + [(0, 1)]
    c = np.zeros(n + 1)
    c[-1] = -1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs", options=OPTIONS)
    return -float(res.fun) if res.status == 0 else None


def solve_dual(inst: LaminarInstance, ell):
    """Dual of the repair LP (2.2) in the general form min{D(z; p): R z <= c, P z <= d, P z >= l d}
    with R = [A; I], c = [C; U], P = I and D(z; p) = sum_i w_i |z_i - p_i|.

    max -c'a - d'h + l d'v - p'alpha + p'beta
    s.t. R'a + h - v + alpha - beta >= 0,  alpha + beta <= w,  all >= 0.
    Requires U <= d so that P z <= d is implied by z <= U.
    """
    if any(inst.U[i] > inst.d[i] for i in range(inst.n)):
        raise ValueError("solve_dual requires U <= d")
    ell = as_q(ell)
    n = inst.n
    A, caps = _incidence(inst)
    R = vstack([A, identity(n, format="csr")], format="csr")
    cvec = np.concatenate([caps, np.array([float(v) for v in inst.U])])
    nr = R.shape[0]
    d = np.array([float(v) for v in inst.d])
    p = np.array([float(v) for v in inst.p])
    w = np.array([float(v) for v in inst.w])
    I = identity(n, format="csr")
    # variables: a (nr), h (n), v (n), alpha (n), beta (n)
    G = hstack([R.T, I, -I, I, -I], format="csr")          # G y >= 0  ->  -G y <= 0
    S = hstack([csr_matrix((n, nr + 2 * n)), I, I], format="csr")
    A_ub = vstack([-G, S], format="csr")
    b_ub = np.concatenate([np.zeros(n), w])
    dl = np.array([float(ell * inst.d[i]) for i in range(n)])
    obj = np.concatenate([cvec, d, -dl, p, -p])             # minimise the negated dual objective
    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * (nr + 4 * n), method="highs",
                  options=OPTIONS)
    out = _result(res)
    if res.status == 0:
        out["value"] = -float(res.fun)
    return out
