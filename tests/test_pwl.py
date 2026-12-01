from fractions import Fraction as Q

import pytest

from lrf import pwl


def test_rejects_float():
    with pytest.raises(TypeError):
        pwl.as_q(0.1)
    assert pwl.as_q("3/10") == Q(3, 10)


def test_add_and_evaluate():
    f = ((Q(0), Q(0)), (Q(1, 2), Q(1)), (Q(1), Q(1)))
    g = pwl.affine(1, 2, 1)
    h = pwl.add_many([f, g])
    for x in (Q(0), Q(1, 4), Q(1, 2), Q(3, 4), Q(1)):
        assert pwl.evaluate(h, x) == pwl.evaluate(f, x) + pwl.evaluate(g, x)
    assert pwl.interior_knots(h) == 1


def test_clip_and_simplify():
    f = pwl.affine(0, 2, 1)                     # 2x on [0, 1]
    c = pwl.clip_upper(f, 1)
    assert c == ((Q(0), Q(0)), (Q(1, 2), Q(1)), (Q(1), Q(1)))
    assert pwl.clip_upper(f, None) == f
    assert pwl.clip_upper(f, 0) == ((Q(0), Q(0)), (Q(1), Q(0)))
    collinear = ((Q(0), Q(0)), (Q(1, 3), Q(1, 3)), (Q(1), Q(1)))
    assert pwl.simplify(collinear) == ((Q(0), Q(0)), (Q(1), Q(1)))


def test_inverse_right_plateau_and_ends():
    f = ((Q(0), Q(4)), (Q(1, 5), Q(4)), (Q(2, 5), Q(12)))
    assert pwl.inverse_right(f, 3) is None
    assert pwl.inverse_right(f, 4) == Q(1, 5)          # rightmost point of the plateau
    assert pwl.inverse_right(f, 6) == Q(1, 4)
    assert pwl.inverse_right(f, 100) == Q(2, 5)


def test_singleton_domain():
    f = pwl.affine(3, 7, 0)
    assert f == ((Q(0), Q(3)),)
    assert pwl.add_many([f, f]) == ((Q(0), Q(6)),)
    assert pwl.clip_upper(f, 1) == ((Q(0), Q(1)),)
    assert pwl.inverse_right(f, 3) == 0
