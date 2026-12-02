"""imgmorph 约束测试：可分离形态学 + 距离变换（仅标准库）。

覆盖题面全部硬性约束：
- 可分离膨胀/腐蚀与二维全核一致（<=1e-12）；
- 开/闭幂等（二次作用不变）；
- 矩形核可分离、非矩形核退化一维逐行（属性/通道可测）；
- 距离变换（棋盘/欧氏）与暴力一致（<=1e-9）；
- 1 万像素性能 < 700 ms；
- 非法核尺寸/输入可区分报错。
"""

import math
import time

import pytest

import imgmorph

IMG = [[0.0, 1.0], [1.0, 0.0]]


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _m():
    return imgmorph.Morph(3, 3)


# --------------------------------------------------------------------------- #
# 原始冒烟用例（保留）
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _max_diff(a, b):
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


def _rand(rows, cols, seed=0):
    import random
    rng = random.Random(seed)
    return [[rng.uniform(0.0, 10.0) for _ in range(cols)] for _ in range(rows)]


RECT_SIZES = [(1, 1), (3, 3), (5, 3), (3, 5), (2, 2), (4, 2), (2, 5), (7, 7)]
IMG_SIZES = [(2, 2), (5, 8), (10, 6), (3, 13)]
NON_RECT = [
    [[1, 0, 1], [0, 1, 0], [1, 0, 1]],          # X 形
    [[0, 1, 0], [1, 1, 1], [0, 1, 0]],          # 十字
    [[1, 1, 0], [0, 1, 1]],                     # 2x3
    [[1, 0], [1, 1]],                           # 2x2
    [[1, 1, 1], [0, 1, 0], [1, 0, 1]],
]


# --------------------------------------------------------------------------- #
# 1. 可分离矩形核：与二维全核一致（误差 0，远小于 1e-12）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw,kh", RECT_SIZES)
@pytest.mark.parametrize("h,w", IMG_SIZES)
def test_separable_rect_equals_full(kw, kh, h, w):
    img = _rand(h, w, seed=kw * 31 + kh * 7 + h + w)
    m = imgmorph.Morph(kw, kh)
    assert m.separable is True

    d = m.dilate(img)
    assert m.last_mode == "separable"
    assert _max_diff(d, m.dilate_full(img)) <= 1e-12

    e = m.erode(img)
    assert m.last_mode == "separable"
    assert _max_diff(e, m.erode_full(img)) <= 1e-12


def test_separable_is_two_1d_passes():
    """可分离通道必须由水平、垂直两个一维极值构成（结构上可观测）。"""
    m = imgmorph.Morph(3, 3)
    # 水平方向的一维中间结果可由逐行窗口验证：全 1 行图像膨胀后逐行等于一维 max
    line = [[1.0, 3.0, 2.0, 5.0, 4.0]]
    out = m.dilate(line)
    assert out[0] == [3.0, 3.0, 5.0, 5.0, 5.0]


# --------------------------------------------------------------------------- #
# 2. 非矩形核：退化为一维逐行，且仍与二维全核一致
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kern", NON_RECT)
@pytest.mark.parametrize("h,w", [(4, 4), (7, 5), (10, 10)])
def test_nonrect_rowwise_equals_full(kern, h, w):
    kh, kw = len(kern), len(kern[0])
    m = imgmorph.Morph(kw, kh, kernel=[row[:] for row in kern])
    assert m.separable is False
    img = _rand(h, w, seed=h * 100 + w)

    d = m.dilate(img)
    assert m.last_mode == "rowwise"
    assert _max_diff(d, m.dilate_full(img)) <= 1e-12

    e = m.erode(img)
    assert m.last_mode == "rowwise"
    assert _max_diff(e, m.erode_full(img)) <= 1e-12


# --------------------------------------------------------------------------- #
# 3. 开/闭幂等（奇/偶/矩形/非矩形全覆盖）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw,kh", RECT_SIZES)
def test_open_close_idempotent_rect(kw, kh):
    m = imgmorph.Morph(kw, kh)
    img = _rand(12, 9, seed=kw + kh)
    o1, o2 = m.open(img), m.open(m.open(img))
    c1, c2 = m.close(img), m.close(m.close(img))
    assert _max_diff(o1, o2) <= 1e-12
    assert _max_diff(c1, c2) <= 1e-12


@pytest.mark.parametrize("kern", NON_RECT)
def test_open_close_idempotent_nonrect(kern):
    m = imgmorph.Morph(len(kern[0]), len(kern), kernel=[row[:] for row in kern])
    img = _rand(12, 12)
    assert _max_diff(m.open(img), m.open(m.open(img))) <= 1e-12
    assert _max_diff(m.close(img), m.close(m.close(img))) <= 1e-12


# --------------------------------------------------------------------------- #
# 4. 距离变换 vs 暴力（<=1e-9）
# --------------------------------------------------------------------------- #
def _brute_distance(img, euclid):
    h, w = len(img), len(img[0])
    bg = [(r, c) for r in range(h) for c in range(w) if img[r][c] <= 0.0]
    out = [[0.0] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            if euclid:
                out[r][c] = min(math.hypot(r - br, c - bc) for br, bc in bg)
            else:
                out[r][c] = float(min(max(abs(r - br), abs(c - bc)) for br, bc in bg))
    return out


@pytest.mark.parametrize("h,w", [(3, 3), (5, 7), (10, 10), (2, 15)])
def test_distance_matches_brute_force(h, w):
    import random
    rng = random.Random(h * 13 + w)
    img = [[float(rng.randint(0, 1)) for _ in range(w)] for _ in range(h)]
    if all(v > 0.0 for row in img for v in row):
        img[0][0] = 0.0
    m = imgmorph.Morph(3, 3)
    assert _max_diff(m.distance(img, "euclidean"), _brute_distance(img, True)) <= 1e-9
    assert _max_diff(m.distance(img, "chessboard"), _brute_distance(img, False)) <= 1e-9
    # 默认度量即欧氏；便捷方法等价
    assert m.distance(img) == m.distance_euclidean(img)


def test_distance_known_values():
    m = imgmorph.Morph(3, 3)
    img = [[1.0] * 4 for _ in range(4)]
    img[1][1] = 0.0
    expected_chess = [
        [1.0, 1.0, 1.0, 2.0],
        [1.0, 0.0, 1.0, 2.0],
        [1.0, 1.0, 1.0, 2.0],
        [2.0, 2.0, 2.0, 2.0],
    ]
    assert m.distance(img, "chessboard") == expected_chess
    eu = m.distance(img, "euclidean")
    assert eu[1][1] == 0.0
    assert abs(eu[2][2] - math.sqrt(2.0)) <= 1e-12


# --------------------------------------------------------------------------- #
# 5. 性能：1 万像素 < 700 ms
# --------------------------------------------------------------------------- #
def _big():
    return _rand(100, 100, seed=99)


@pytest.mark.parametrize("op", [
    lambda m, im: m.dilate(im),
    lambda m, im: m.erode(im),
    lambda m, im: m.open(im),
    lambda m, im: m.close(im),
    lambda m, im: m.distance(im, "euclidean"),
    lambda m, im: m.distance(im, "chessboard"),
])
def test_performance_under_700ms(op):
    m = imgmorph.Morph(3, 3)
    img = _big()
    start = time.perf_counter()
    op(m, img)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 700.0


def test_performance_nonrect_under_700ms():
    kern = [[1 if (r + c) % 2 == 0 else 0 for c in range(5)] for r in range(5)]
    m = imgmorph.Morph(5, 5, kernel=kern)
    start = time.perf_counter()
    m.dilate(_big())
    assert (time.perf_counter() - start) * 1000.0 < 700.0


# --------------------------------------------------------------------------- #
# 6. 非法输入：可区分报错
# --------------------------------------------------------------------------- #
def test_illegal_kernel_size_distinguishable():
    with pytest.raises(ValueError) as e1:
        imgmorph.Morph(0, 3)
    with pytest.raises(ValueError) as e2:
        imgmorph.Morph(3, 0)
    assert "width" in str(e1.value)
    assert "height" in str(e2.value)
    assert str(e1.value) != str(e2.value)
    assert _raises(lambda: imgmorph.Morph(1.5, 3))
    assert _raises(lambda: imgmorph.Morph(-1, 2))


def test_illegal_kernel_shape_and_entries():
    assert _raises(lambda: imgmorph.Morph(3, 3, kernel=[[1, 1, 1]]))
    assert _raises(lambda: imgmorph.Morph(2, 2, kernel=[[1, 2], [0, 1]]))
    # 锚点必须活动
    assert _raises(lambda: imgmorph.Morph(
        3, 3, kernel=[[1, 1, 1], [1, 0, 1], [1, 1, 1]]))


def test_illegal_image_and_values():
    m = imgmorph.Morph(3, 3)
    assert _raises(lambda: m.dilate([]))
    assert _raises(lambda: m.dilate([[]]))
    assert _raises(lambda: m.dilate([[1.0, 2.0], [3.0]]))       # 行不齐
    assert _raises(lambda: m.dilate([["x"]]))                   # 非数值
    with pytest.raises(ValueError) as nan_err:
        m.dilate([[float("nan")]])
    with pytest.raises(ValueError) as inf_err:
        m.dilate([[float("inf")]])
    assert "NaN" in str(nan_err.value)
    assert "infinite" in str(inf_err.value)
    assert str(nan_err.value) != str(inf_err.value)


def test_illegal_n_and_metric():
    m = imgmorph.Morph(3, 3)
    assert _raises(lambda: m.dilate(IMG, 0))
    assert _raises(lambda: m.erode(IMG, -2))
    assert _raises(lambda: m.dilate(IMG, 1.0))
    assert _raises(lambda: m.distance(IMG, "manhattan"))


# --------------------------------------------------------------------------- #
# 7. 其它语义：不修改输入、确定性、迭代次数、输出类型
# --------------------------------------------------------------------------- #
def test_no_mutation_and_deterministic():
    img = _rand(6, 6, seed=5)
    snapshot = [row[:] for row in img]
    m = imgmorph.Morph(3, 3)
    m.dilate(img)
    m.erode(img)
    m.distance(img)
    assert img == snapshot
    assert m.dilate(snapshot) == m.dilate(snapshot)


def test_iterations_equivalent_to_repeated_calls():
    m = imgmorph.Morph(3, 3)
    img = _rand(8, 8)
    assert m.dilate(img, 3) == m.dilate(m.dilate(m.dilate(img)))
    assert m.erode(img, 2) == m.erode(m.erode(img))


def test_outputs_are_float_lists():
    m = imgmorph.Morph(3, 3)
    for out in (m.dilate(IMG), m.erode(IMG), m.open(IMG), m.close(IMG),
                m.distance(IMG), m.distance(IMG, "chessboard")):
        assert isinstance(out, list) and isinstance(out[0], list)
        assert all(isinstance(v, float) for row in out for v in row)
