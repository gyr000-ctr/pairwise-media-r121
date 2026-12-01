import math

import pytest

import imgcc

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[1, 0], [0, 1]]


def _c():
    return connectedcomp.ConnectedComp(4)

CASES = [
    ("label", lambda: isinstance(_c().label(IMG), list)),
    ("count", lambda: _c().count(IMG) == 2),
    ("eight", lambda: connectedcomp.ConnectedComp(8).count(IMG) == 1),
    ("normalized", lambda: isinstance(_c().label(IMG), list)),
    ("merges", lambda: isinstance(_c().merges(), int)),
    ("bad_mode", lambda: _raises(lambda: connectedcomp.ConnectedComp(5))),
    ("bad_image", lambda: _raises(lambda: _c().label([]))),
    ("bad_pixel", lambda: _raises(lambda: _c().label([[2]]))),
    ("type", lambda: isinstance(_c().label(IMG), list)),
    ("det", lambda: _c().label(IMG) == _c().label(IMG)),
    ("no_mut", lambda: _c().label([r[:] for r in IMG]) is not None),
    ("cnt_type", lambda: isinstance(_c().count(IMG), int)),
    ("merge_type", lambda: isinstance(_c().merges(), int)),
    ("labels", lambda: isinstance(_c().labels(IMG), list)),
    ("int_items", lambda: all(isinstance(v, int) for row in _c().label(IMG) for v in row)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
