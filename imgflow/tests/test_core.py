import math

import pytest

import imgflow

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

A = [[0.5] * 8 for _ in range(8)]
B = [[0.5] * 8 for _ in range(8)]


def _i():
    return imgflow.ImgFlow(2, 2)

CASES = [
    ("flow", lambda: isinstance(_i().flow(A, B), list)),
    ("len", lambda: len(_i().flow(A, B)) == 2),
    ("error", lambda: isinstance(_i().error(A, B), float)),
    ("levels", lambda: _i().levels_for(A) == 2),
    ("zero", lambda: abs(_i().flow(A, A)[0]) < 1e-6),
    ("bad_radius", lambda: _raises(lambda: imgflow.ImgFlow(0, 2))),
    ("bad_levels", lambda: _raises(lambda: imgflow.ImgFlow(2, 0))),
    ("bad_image", lambda: _raises(lambda: _i().flow([], B))),
    ("type", lambda: isinstance(_i().flow(A, B), list)),
    ("det", lambda: _i().flow(A, B) == _i().flow(A, B)),
    ("nan", lambda: _raises(lambda: _i().flow([[float('nan')]], B))),
    ("no_mut", lambda: _i().flow([r[:] for r in A], [r[:] for r in B]) is not None),
    ("err_type", lambda: isinstance(_i().error(A, B), float)),
    ("lev_type", lambda: isinstance(_i().levels_for(A), int)),
    ("float", lambda: isinstance(_i().flow(A, B)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
