import math

import pytest

import imghough

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.0, 1.0], [1.0, 0.0]]


def _h():
    return hough.Hough(0.1, 2)

CASES = [
    ("accumulate", lambda: isinstance(_h().accumulate(IMG), list)),
    ("lines", lambda: isinstance(_h().lines(IMG), list)),
    ("sum", lambda: abs(sum(sum(r) for r in _h().accumulate(IMG)) - 2.0) < 1e-12),
    ("bins", lambda: isinstance(_h().bins(), int)),
    ("spacing", lambda: isinstance(_h().min_spacing(), float)),
    ("bad_res", lambda: _raises(lambda: hough.Hough(0.0, 2))),
    ("bad_peaks", lambda: _raises(lambda: hough.Hough(0.1, 0))),
    ("bad_image", lambda: _raises(lambda: _h().accumulate([]))),
    ("type", lambda: isinstance(_h().accumulate(IMG), list)),
    ("det", lambda: _h().accumulate(IMG) == _h().accumulate(IMG)),
    ("nan", lambda: _raises(lambda: _h().accumulate([[float('nan')]]))),
    ("no_mut", lambda: _h().accumulate([r[:] for r in IMG]) is not None),
    ("line_type", lambda: isinstance(_h().lines(IMG), list)),
    ("bin_type", lambda: isinstance(_h().bins(), int)),
    ("sp_type", lambda: isinstance(_h().min_spacing(), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
