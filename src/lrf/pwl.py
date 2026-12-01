"""Exact rational piecewise-linear (PWL) functions on a closed interval [0, lm].

A PWL function is a tuple of knots ((x0, v0), ..., (xk, vk)) with Fraction
coordinates, x0 = 0 < x1 < ... < xk = lm. A singleton domain (lm = 0) is the
one-knot tuple ((0, v),). All arithmetic is exact; floats are rejected.
"""
from __future__ import annotations

from bisect import bisect_right
from fractions import Fraction
from numbers import Rational

Q = Fraction


def as_q(value) -> Fraction:
    """Convert int, Fraction or a decimal/fraction string to Fraction; reject floats."""
    if isinstance(value, bool):
        raise TypeError("booleans are not numbers here")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Rational):
        return Fraction(value.numerator, value.denominator)
    if isinstance(value, str):
        return Fraction(value)
    raise TypeError(f"exact arithmetic only: got {type(value).__name__} {value!r}")


def affine(a, b, lm):
    """a + b*x on [0, lm]."""
    a, b, lm = as_q(a), as_q(b), as_q(lm)
    if lm == 0:
        return ((Q(0), a),)
    return ((Q(0), a), (lm, a + b * lm))


def constant(a, lm):
    return affine(a, 0, lm)


def evaluate(f, x):
    """Value of f at x (x is clamped to the domain)."""
    x = as_q(x)
    if len(f) == 1 or x <= f[0][0]:
        return f[0][1]
    if x >= f[-1][0]:
        return f[-1][1]
    xs = [k[0] for k in f]
    j = bisect_right(xs, x)            # f[j-1].x <= x < f[j].x
    (xa, va), (xb, vb) = f[j - 1], f[j]
    if x == xa:
        return va
    return va + (vb - va) * (x - xa) / (xb - xa)


def slopes(f):
    return [(vb - va) / (xb - xa) for (xa, va), (xb, vb) in zip(f[:-1], f[1:])]


def simplify(f):
    """Remove interior knots where the slope does not change (exact test)."""
    if len(f) <= 2:
        return tuple(f)
    out = [f[0]]
    for i in range(1, len(f) - 1):
        (xa, va), (xb, vb), (xc, vc) = out[-1], f[i], f[i + 1]
        if (vb - va) * (xc - xb) != (vc - vb) * (xb - xa):
            out.append(f[i])
    out.append(f[-1])
    return tuple(out)


def add_many(fs):
    """Exact sum of PWL functions on the same domain, by a sweep over slope changes.

    Cost O(K log K), K = total number of knots; this keeps nodes with many
    children (stars) linear-logarithmic instead of quadratic.
    """
    fs = list(fs)
    if not fs:
        raise ValueError("empty sum")
    lm = fs[0][-1][0]
    for f in fs:
        if f[-1][0] != lm or f[0][0] != 0:
            raise ValueError("domains differ")
    if lm == 0:
        return ((Q(0), sum(f[0][1] for f in fs)),)
    v0 = sum(f[0][1] for f in fs)
    slope = Q(0)
    events = {}
    for f in fs:
        sl = slopes(f)
        slope += sl[0]
        for j in range(1, len(f) - 1):
            dx = f[j][0]
            events[dx] = events.get(dx, Q(0)) + (sl[j] - sl[j - 1])
    out = [(Q(0), v0)]
    x_prev, v = Q(0), v0
    for x in sorted(events):
        v = v + slope * (x - x_prev)
        out.append((x, v))
        slope += events[x]
        x_prev = x
    out.append((lm, v + slope * (lm - x_prev)))
    return simplify(out)


def add(f, g):
    return add_many([f, g])


def scale(f, c):
    c = as_q(c)
    return tuple((x, c * v) for x, v in f)


def shift(f, c):
    c = as_q(c)
    return tuple((x, v + c) for x, v in f)


def clip_upper(f, cap):
    """min(cap, f) for a nondecreasing PWL f; cap=None means no cap."""
    if cap is None:
        return tuple(f)
    cap = as_q(cap)
    if f[0][1] >= cap:
        return constant(cap, f[-1][0])
    out = [f[0]]
    for (xa, va), (xb, vb) in zip(f[:-1], f[1:]):
        if vb <= cap:
            out.append((xb, vb))
            continue
        xc = xa + (cap - va) * (xb - xa) / (vb - va)
        if xc > xa:
            out.append((xc, cap))
        out.append((f[-1][0], cap))
        return simplify(out)
    return simplify(out)


def is_nondecreasing(f):
    return all(vb >= va for (_, va), (_, vb) in zip(f[:-1], f[1:]))


def is_convex(f):
    s = slopes(f)
    return all(b >= a for a, b in zip(s[:-1], s[1:]))


def interior_knots(f):
    """Number of knots strictly inside the domain after simplification."""
    g = simplify(f)
    return max(0, len(g) - 2)


def inverse_right(f, budget):
    """Lambda(B) of (3.4): the rightmost x with f(x) <= B for nondecreasing f.

    Returns None when B < f(0) (repair impossible within budget) and the domain
    end when B >= f(lm). On an initial plateau the rightmost point is returned.
    """
    budget = as_q(budget)
    if budget < f[0][1]:
        return None
    if budget >= f[-1][1]:
        return f[-1][0]
    for j in range(1, len(f)):
        if f[j][1] > budget:
            (xa, va), (xb, vb) = f[j - 1], f[j]
            return xa + (budget - va) * (xb - xa) / (vb - va)
    return f[-1][0]  # pragma: no cover  (unreachable for nondecreasing f)


def to_strings(f):
    return [[str(x), str(v)] for x, v in f]
