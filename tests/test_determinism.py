import random

from lrf import generators as G
from lrf import transform as T


def test_generators_are_seed_deterministic():
    a = [G.v2_rational(random.Random(301126), 7, t).fingerprint() for t in range(5)]
    b = [G.v2_rational(random.Random(301126), 7, t).fingerprint() for t in range(5)]
    assert a == b
    t1 = T.lossy_tree_v2(random.Random(1)).to_json()
    t2 = T.lossy_tree_v2(random.Random(1)).to_json()
    assert t1 == t2
