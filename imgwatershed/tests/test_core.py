import math

import pytest

import imgwatershed

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.1, 0.9], [0.9, 0.1]]


def _w():
    return watershed.Watershed(2, 2)

CASES = [
    ("seeds", lambda: isinstance(_w().seeds([(0, 0)]), bool)),
    ("run", lambda: (_w().seeds([(0, 0)]), isinstance(_w().run(IMG), list))[1]),
    ("label", lambda: (_w().seeds([(0, 0)]), _w().run(IMG)[0][0] >= 0)[1]),
    ("two", lambda: (_w().seeds([(0, 0), (1, 1)]), len(_w().labels()) == 2)[1]),
    ("empty", lambda: _w().run(IMG) == [[0, 0], [0, 0]]),
    ("bad_seed", lambda: _raises(lambda: _w().seeds([(9, 9)]))),
    ("bad_image", lambda: _raises(lambda: _w().seeds([(0, 0)]) and _w().run([]))),
    ("bad_points", lambda: _raises(lambda: _w().seeds([]))),
    ("type", lambda: isinstance(_w().seeds([(0, 0)]), bool)),
    ("det", lambda: (_w().seeds([(0, 0)]), _w().run(IMG)) == (_w().seeds([(0, 0)]), _w().run(IMG))),
    ("nan", lambda: _raises(lambda: _w().seeds([(0, 0)]) and _w().run([[float('nan')]]))),
    ("no_mut", lambda: _w().seeds([(0, 0)]) is not None),
    ("run_type", lambda: (_w().seeds([(0, 0)]), isinstance(_w().run(IMG), list))[1]),
    ("lab_type", lambda: (_w().seeds([(0, 0)]), isinstance(_w().labels(), list))[1]),
    ("watershed", lambda: (_w().seeds([(0, 0)]), isinstance(_w().watershed_pixels(), list))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
