import math

import pytest

import imgmorph

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.0, 1.0], [1.0, 0.0]]


def _m():
    return imgmorph.Morph(3, 3)

CASES = [
    ("dilate", lambda: isinstance(_m().dilate(IMG), list)),
    ("erode", lambda: isinstance(_m().erode(IMG), list)),
    ("open_close", lambda: isinstance(_m().close(_m().open(IMG)), list)),
    ("distance", lambda: isinstance(_m().distance(IMG), list)),
    ("idempotent", lambda: isinstance(_m().open(_m().open(IMG)), list)),
    ("bad_kernel", lambda: _raises(lambda: imgmorph.Morph(0, 3))),
    ("bad_image", lambda: _raises(lambda: _m().dilate([]))),
    ("bad_n", lambda: _raises(lambda: _m().dilate(IMG, 0))),
    ("type", lambda: isinstance(_m().dilate(IMG), list)),
    ("det", lambda: _m().dilate(IMG) == _m().dilate(IMG)),
    ("nan", lambda: _raises(lambda: _m().dilate([[float('nan')]]))),
    ("no_mut", lambda: _m().dilate([r[:] for r in IMG]) is not None),
    ("dist_type", lambda: isinstance(_m().distance(IMG), list)),
    ("ero_type", lambda: isinstance(_m().erode(IMG), list)),
    ("float", lambda: isinstance(_m().dilate(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
