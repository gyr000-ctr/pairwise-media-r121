"""imgflow 题面约束的契约测试（仅依赖 Python 标准库与 pytest）。

这些测试把 README 题面中的每条硬约束都变成可执行断言，并附带独立于
实现的暴力预言机：

* ``levels_for`` 必须精确等于 ``floor(log2(min(w,h))) - 1``；
* 非法窗口半径与非法金字塔层数必须抛出**可区分**的 ValueError 子类，
  且异常类从 ``imgflow`` 包命名空间导出；
* 非法图像（空、参差、NaN/Inf、非数值、尺寸不符）抛 InvalidImageError；
* 必须真实构建高斯金字塔并逐层 LK（诊断信息可测）；
* 整体位移与独立的**暴力最小二乘**（整数候选穷举 SSD）一致 <= 1e-9；
* 纯平移场（整数/分数位移、结构化/随机纹理）估计误差 <= 0.5 像素；
* IRLS/LK 迭代残差单调下降且历史可读取；
* 输入不被修改、结果确定性、返回 [float, float]；
* 1 万像素性能 <= 900 ms。

运行：``cd imgflow && python -m pytest tests -q``
"""

import math
import random
import time

import pytest

import imgflow
from imgflow import ImgFlow
from imgflow.core import (
    ImgFlowError,
    InvalidRadiusError,
    InvalidLevelsError,
    InvalidImageError,
    InvalidWindowRadiusError,
    InvalidPyramidLevelsError,
    canonical_levels,
)


# ---------------------------------------------------------------------------
# 独立测试夹具与预言机（与实现分开编写，使用最直白的纯 Python 写法）
# ---------------------------------------------------------------------------
def _smooth_texture(h, w, seed):
    """低频正弦 + 高斯光斑的结构化纹理（亚像素 LK 的友好场景）。"""
    rng = random.Random(seed)
    img = [
        [
            0.5
            + 0.25 * math.sin(0.21 * x + 0.7)
            + 0.20 * math.cos(0.17 * y + 1.3)
            + 0.12 * math.sin(0.11 * (x + y))
            for x in range(w)
        ]
        for y in range(h)
    ]
    for _ in range(12):
        cx = rng.uniform(0, w)
        cy = rng.uniform(0, h)
        amp = rng.uniform(-0.3, 0.3)
        sig = rng.uniform(4.0, 12.0)
        for y in range(h):
            for x in range(w):
                img[y][x] += amp * math.exp(
                    -((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sig * sig)
                )
    return [[min(1.0, max(0.0, v)) for v in row] for row in img]


def _noise_texture(h, w, seed):
    """均匀随机灰度纹理（强梯度、无低频平滑）。"""
    rng = random.Random(seed)
    return [[rng.random() for _ in range(w)] for _ in range(h)]


def _blocks_texture(h, w, seed):
    """随机矩形块 + 线性梯度（边缘丰富的结构化纹理）。"""
    rng = random.Random(seed)
    img = [[0.0] * w for _ in range(h)]
    for _ in range(25):
        x0 = rng.randint(0, w - 1)
        y0 = rng.randint(0, h - 1)
        bw = rng.randint(3, 20)
        bh = rng.randint(3, 20)
        v = rng.random()
        for y in range(y0, min(h, y0 + bh)):
            for x in range(x0, min(w, x0 + bw)):
                img[y][x] = v
    for y in range(h):
        for x in range(w):
            img[y][x] = min(1.0, max(0.0, img[y][x] + 0.15 * x / w + 0.10 * y / h))
    return img


def _shift_integer(image, dx, dy, fill=0.0):
    """生成 B[y][x] = A[y+dy][x+dx]（越界填 fill）。

    按本模块约定 ``A[y,x] ~ B[y+d_y, x+d_x]``，该对图像的真实光流为
    ``(-dx, -dy)``。
    """
    h = len(image)
    w = len(image[0])
    out = [[fill] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            sy = y + dy
            sx = x + dx
            if 0 <= sy < h and 0 <= sx < w:
                out[y][x] = image[sy][sx]
    return out


def _shift_bilinear(image, dx, dy):
    """双线性重采样生成 B[y][x] = bilinear(A, y+dy, x+dx)（边缘钳制）。"""
    h = len(image)
    w = len(image[0])

    def sample(y, x):
        y = min(max(y, 0.0), h - 1.0)
        x = min(max(x, 0.0), w - 1.0)
        y0 = int(math.floor(y))
        x0 = int(math.floor(x))
        fy = y - y0
        fx = x - x0
        y1 = min(y0 + 1, h - 1)
        x1 = min(x0 + 1, w - 1)
        return (
            (image[y0][x0] * (1 - fx) + image[y0][x1] * fx) * (1 - fy)
            + (image[y1][x0] * (1 - fx) + image[y1][x1] * fx) * fy
        )

    return [
        [sample(y + dy, x + dx) for x in range(w)]
        for y in range(h)
    ]


def _brute_force_integer_ls(a, b, radius_search):
    """独立的暴力最小二乘预言机：在整数位移网格上穷举 masked SSD。

    最小化 ``sum_{有效重叠} (A[y,x] - B[y+dy,x+dx])^2``（SSD 即最小二乘
    目标），返回使 SSD 最小的 ``(dx, dy, ssd)``。纯整数候选下双线性采样
    退化为直接取像素。
    """
    h = len(a)
    w = len(a[0])
    best = None
    for dy in range(-radius_search, radius_search + 1):
        for dx in range(-radius_search, radius_search + 1):
            sse = 0.0
            n = 0
            for y in range(h):
                wy = y + dy
                if wy < 0 or wy >= h:
                    continue
                row_b = b[wy]
                row_a = a[y]
                for x in range(w):
                    wx = x + dx
                    if wx < 0 or wx >= w:
                        continue
                    r = row_a[x] - row_b[wx]
                    sse += r * r
                    n += 1
            if n == 0:
                continue
            if best is None or sse < best[2]:
                best = (float(dx), float(dy), sse)
    return best[0], best[1], best[2]


# ---------------------------------------------------------------------------
# 1. 金字塔层数公式
# ---------------------------------------------------------------------------
LEVEL_CASES = [
    (8, 8, 2),
    (16, 16, 3),
    (32, 32, 4),
    (64, 64, 5),
    (100, 100, 5),
    (128, 128, 6),
    (256, 256, 7),
    (7, 13, 1),     # min=7 -> floor(log2 7)-1 = 2-1 = 1
    (4, 4, 1),
    (2, 2, 0),      # 公式原样允许 0
    (1, 1, -1),     # 公式原样允许 -1
]


@pytest.mark.parametrize("h,w,expected", LEVEL_CASES)
def test_levels_for_matches_formula_exactly(h, w, expected):
    image = _smooth_texture(h, w, seed=h * 1000 + w) if h >= 2 and w >= 2 else [[0.5] * w for _ in range(h)]
    f = ImgFlow(2, 2)
    got = f.levels_for(image)
    assert isinstance(got, int)
    formula = int(math.floor(math.log2(min(h, w)))) - 1
    assert got == expected == formula
    # 题面给出的 <=1e-12 容差语义（对整数结果即严格相等）。
    assert abs(got - (math.floor(math.log2(min(h, w))) - 1)) <= 1e-12
    # 模块级入口与 core 函数一致。
    assert imgflow.levels_for(image) == expected
    assert canonical_levels(image) == expected


def test_levels_for_uses_min_dimension_not_max():
    img = _smooth_texture(200, 32, seed=1)  # min=32 -> 4
    assert ImgFlow(2, 2).levels_for(img) == 4


# ---------------------------------------------------------------------------
# 2. 非法半径 / 非法层数：可区分报错，且都是 ValueError
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [0, -1, -5, 1.0, 2.5, "2", True, False, None])
def test_invalid_radius_raises_distinct_error(bad):
    with pytest.raises(InvalidRadiusError):
        ImgFlow(bad, 2)
    # 语义别名指向同一异常类，同样可捕获。
    with pytest.raises(InvalidWindowRadiusError):
        ImgFlow(bad, 2)
    try:
        ImgFlow(bad, 2)
    except ValueError as exc:
        assert isinstance(exc, ImgFlowError)
        assert type(exc) is InvalidRadiusError


@pytest.mark.parametrize("bad", [0, -1, -3, 1.0, 3.0, "2", True, False, None])
def test_invalid_levels_raises_distinct_error(bad):
    with pytest.raises(InvalidLevelsError):
        ImgFlow(2, bad)
    with pytest.raises(InvalidPyramidLevelsError):
        ImgFlow(2, bad)
    try:
        ImgFlow(2, bad)
    except ValueError as exc:
        assert isinstance(exc, ImgFlowError)
        assert type(exc) is InvalidLevelsError


def test_radius_and_levels_errors_are_distinguishable():
    radius_exc = levels_exc = image_exc = None
    try:
        ImgFlow(0, 2)
    except InvalidRadiusError as exc:
        radius_exc = exc
    try:
        ImgFlow(2, 0)
    except InvalidLevelsError as exc:
        levels_exc = exc
    f = ImgFlow(2, 2)
    try:
        f.flow([], [[0.5] * 8 for _ in range(8)])
    except InvalidImageError as exc:
        image_exc = exc

    assert radius_exc is not None and levels_exc is not None and image_exc is not None
    # 三类错误类型互不相同。
    assert type(radius_exc) is not type(levels_exc)
    assert type(radius_exc) is not type(image_exc)
    assert type(levels_exc) is not type(image_exc)
    # 半径错误不是层数/图像错误，反之亦然；全部仍是 ValueError。
    assert not isinstance(radius_exc, (InvalidLevelsError, InvalidImageError))
    assert not isinstance(levels_exc, (InvalidRadiusError, InvalidImageError))
    assert all(isinstance(e, ValueError) for e in (radius_exc, levels_exc, image_exc))
    assert issubclass(ImgFlowError, ValueError)
    # 包命名空间导出了这些类。
    assert imgflow.InvalidRadiusError is InvalidRadiusError
    assert imgflow.InvalidLevelsError is InvalidLevelsError
    assert imgflow.InvalidImageError is InvalidImageError
    assert imgflow.ImgFlow is ImgFlow


# ---------------------------------------------------------------------------
# 3. 非法图像
# ---------------------------------------------------------------------------
GOOD = [[0.5] * 8 for _ in range(8)]


@pytest.mark.parametrize(
    "bad_image",
    [
        [],
        [[]],
        [[1, 2], [3]],                 # 行列不齐
        [[float("nan")]] + [[0.0] * 1 for _ in range(0)],  # 单像素 NaN
        [[float("inf")] * 2, [0.0, 1.0]],
        [["x", "y"], [1.0, 2.0]],      # 非数值
        [[None, 0.0], [1.0, 2.0]],
    ],
)
def test_invalid_images_raise(bad_image):
    f = ImgFlow(2, 2)
    with pytest.raises(InvalidImageError):
        f.flow(bad_image, GOOD if len(bad_image) != 1 or len(bad_image[0]) != 1 else GOOD)


def test_nan_pair_raises_value_error():
    # 冒烟用例：1x1 NaN 对 8x8 常量图也必须报错（NaN 先于尺寸检查）。
    with pytest.raises(ValueError):
        ImgFlow(2, 2).flow([[float("nan")]], GOOD)


def test_shape_mismatch_raises_image_error():
    a = _smooth_texture(8, 8, 1)
    b = _smooth_texture(4, 4, 2)
    with pytest.raises(InvalidImageError):
        ImgFlow(2, 2).flow(a, b)
    with pytest.raises(InvalidImageError):
        ImgFlow(2, 2).error(a, b)


# ---------------------------------------------------------------------------
# 4. 高斯金字塔真实构建 + 逐层诊断
# ---------------------------------------------------------------------------
def test_pyramid_is_built_with_configured_depth_and_halving():
    a = _smooth_texture(64, 64, seed=11)
    b = _shift_bilinear(a, 1.0, -1.0)
    f = ImgFlow(radius=2, levels=5)
    d = f.flow(a, b)
    assert isinstance(d, list) and len(d) == 2
    assert f.pyramid_levels == 5
    assert len(f.pyramid_a) == 5 and len(f.pyramid_b) == 5
    sizes = [(len(p), len(p[0])) for p in f.pyramid_a]
    assert sizes[0] == (64, 64)
    for (h0, w0), (h1, w1) in zip(sizes, sizes[1:]):
        assert h1 == (h0 + 1) // 2
        assert w1 == (w0 + 1) // 2
    levels_seen = [rec["level"] for rec in f.layer_history]
    assert levels_seen == [4, 3, 2, 1, 0]  # 自粗到细
    # 每层都有残差历史（被跳过的过粗层至少记录初始残差）。
    for rec in f.layer_history:
        assert isinstance(rec["residual_history"], list) and rec["residual_history"]


def test_pyramid_depth_safe_for_huge_levels_config():
    # 超大 levels 不得死循环；金字塔在 1x1 处停止。
    a = _smooth_texture(8, 8, seed=3)
    f = ImgFlow(2, 10_000)
    d = f.flow(a, a)
    assert d == [0.0, 0.0]
    assert f.pyramid_levels <= 4


# ---------------------------------------------------------------------------
# 5. 整体位移与暴力最小二乘一致（<= 1e-9）—— 题面核心数值约束
# ---------------------------------------------------------------------------
LS_CASES = [
    # seed, size, 生成位移 (gx, gy) of B[y,x]=A[y+gy,x+gx] -> 真实 flow=(-gx,-gy)
    (101, 48, (3, 0)),
    (102, 48, (4, 3)),
    (103, 64, (2, -1)),
    (104, 64, (-3, 2)),
    (105, 80, (5, 3)),
    (106, 32, (1, -1)),
    (107, 56, (-2, -3)),
]


@pytest.mark.parametrize("seed,size,gen_shift", LS_CASES)
def test_flow_matches_brute_force_ls_within_1e_9(seed, size, gen_shift):
    gx, gy = gen_shift
    a = _noise_texture(size, size, seed)
    b = _shift_integer(a, gx, gy, fill=0.0)
    canonical = max(1, int(math.floor(math.log2(size))) - 1)
    f = ImgFlow(radius=2, levels=canonical)
    got = f.flow(a, b)

    # 独立暴力最小二乘预言机：整数网格穷举 SSD。
    ox, oy, ssd = _brute_force_integer_ls(a, b, radius_search=max(8, abs(gx) + 3))
    assert ssd == 0.0 or ssd < 1e-20  # 精确整数平移在重叠区存在零残差解
    # 符号约定：穷举最优位移即本实现的 flow 约定，且应等于真实 (-gx,-gy)。
    assert (ox, oy) == (-float(gx), -float(gy))
    # 金字塔 LK 的整体位移与暴力最小二乘一致到 1e-9。
    assert abs(got[0] - ox) <= 1e-9, (got, (ox, oy))
    assert abs(got[1] - oy) <= 1e-9, (got, (ox, oy))
    # 同时直接核对已知真值（远严于 0.5 像素的精度要求）。
    assert math.hypot(got[0] + gx, got[1] + gy) <= 1e-9


def test_sign_convention_content_right_is_positive_dx():
    # B[y,x] = A[y, x-2]：图案整体向右移动 2 像素 -> flow 第一分量 +2。
    a = _blocks_texture(48, 48, seed=7)
    b = _shift_integer(a, -2, 0)
    d = ImgFlow(2, 4).flow(a, b)
    assert abs(d[0] - 2.0) <= 1e-9
    assert abs(d[1]) <= 1e-9
    # 反向：图案向左 2 -> flow -2。
    b2 = _shift_integer(a, 2, 0)
    d2 = ImgFlow(2, 4).flow(a, b2)
    assert abs(d2[0] + 2.0) <= 1e-9
    assert abs(d2[1]) <= 1e-9


# ---------------------------------------------------------------------------
# 6. 纯平移场估计误差 <= 0.5 像素（分数位移、多纹理）
# ---------------------------------------------------------------------------
ACCURACY_CASES = [
    # (纹理生成器, seed, h, w, 生成位移 gx, gy)；真实 flow = (-gx,-gy)
    (_smooth_texture, 201, 64, 64, 0.7, -1.3),
    (_smooth_texture, 202, 64, 64, 2.3, 1.7),
    (_smooth_texture, 203, 80, 80, -1.5, 0.6),
    (_smooth_texture, 204, 64, 64, 3.1, -2.2),
    (_smooth_texture, 205, 96, 96, 0.25, 0.35),
    (_blocks_texture, 206, 64, 64, 1.5, -2.0),
    (_blocks_texture, 207, 72, 72, -2.7, 1.3),
    (_noise_texture, 208, 64, 64, 0.9, -1.1),
    (_noise_texture, 209, 64, 64, 2.0, 1.5),
    (_noise_texture, 210, 80, 80, -1.2, 2.2),
]


@pytest.mark.parametrize("maker,seed,h,w,gx,gy", ACCURACY_CASES)
def test_pure_translation_error_within_half_pixel(maker, seed, h, w, gx, gy):
    a = maker(h, w, seed)
    b = _shift_bilinear(a, gx, gy)
    levels = max(1, int(math.floor(math.log2(min(h, w)))) - 1)
    f = ImgFlow(radius=2, levels=min(levels, 4))
    d = f.flow(a, b)
    err = math.hypot(d[0] + gx, d[1] + gy)  # 与真实 flow=(-gx,-gy) 的偏差
    assert err <= 0.5, "translation error %.4f px exceeds 0.5: got %s" % (err, d)


def test_large_translation_on_structured_texture():
    a = _smooth_texture(128, 128, seed=301)
    b = _shift_bilinear(a, 10.0, -7.0)
    f = ImgFlow(radius=2, levels=6)  # floor(log2 128)-1 = 6
    d = f.flow(a, b)
    assert math.hypot(d[0] + 10.0, d[1] - 7.0) <= 0.5


# ---------------------------------------------------------------------------
# 7. 迭代收敛：残差单调下降、历史可测
# ---------------------------------------------------------------------------
def test_residual_history_is_monotone_and_measurable():
    a = _noise_texture(64, 64, seed=401)
    b = _shift_integer(a, 2, -1, fill=0.0)
    f = ImgFlow(radius=2, levels=3)
    d = f.flow(a, b)

    hist = f.residual_history
    assert isinstance(hist, list)
    assert len(hist) >= 4, hist
    # 单调不增（线搜索只接受下降步；1e-12 仅为浮点容差）。
    for i in range(len(hist) - 1):
        assert hist[i + 1] <= hist[i] + 1e-12, (i, hist[i], hist[i + 1])
    # 残差显著收敛。
    assert hist[-1] < hist[0] * 1e-2
    # 同一历史通过别名/方法均可读。
    assert f.history is hist
    assert f.residuals() == hist
    assert f.last_flow == d
    # 逐层历史同样单调（被跳过层只有一个初值）。
    for rec in f.layer_history:
        rh = rec["residual_history"]
        assert all(rh[i + 1] <= rh[i] + 1e-12 for i in range(len(rh) - 1))


def test_error_method_returns_float_and_matches_final_residual():
    a = _smooth_texture(48, 48, seed=402)
    b = _shift_bilinear(a, 1.2, -0.8)
    f = ImgFlow(2, 3)
    err = f.error(a, b)
    assert isinstance(err, float)
    assert math.isfinite(err) and err >= 0.0
    # error() 内部完成一次完整估计，其历史末值即返回的 RMS。
    assert abs(f.residual_history[-1] - err) <= 1e-12


def test_identical_constant_image_gives_zero_flow_and_error():
    const = [[0.5] * 8 for _ in range(8)]
    f = ImgFlow(2, 2)
    assert abs(f.flow(const, [row[:] for row in const])[0]) < 1e-6
    assert f.error(const, [row[:] for row in const]) == 0.0


# ---------------------------------------------------------------------------
# 8. 确定性与输入不变性
# ---------------------------------------------------------------------------
def test_deterministic_and_input_not_mutated():
    a = _smooth_texture(40, 40, seed=501)
    b = _shift_bilinear(a, 1.3, 0.9)
    a_snap = [row[:] for row in a]
    b_snap = [row[:] for row in b]

    f1 = ImgFlow(2, 3)
    d1 = f1.flow(a, b)
    d2 = ImgFlow(2, 3).flow(a, b)
    f2 = ImgFlow(2, 3)
    d3 = f2.flow(a, b)
    d4 = f2.flow(a, b)  # 同一实例重复运行

    assert d1 == d2 == d3 == d4
    assert all(isinstance(v, float) for v in d1)
    assert a == a_snap and b == b_snap  # 输入未被修改


# ---------------------------------------------------------------------------
# 9. 性能：1 万像素 <= 900 ms（取多次最优，留足机器抖动余量）
# ---------------------------------------------------------------------------
def test_10k_pixels_under_900_ms():
    h = w = 100
    assert h * w == 10_000
    a = _smooth_texture(h, w, seed=601)
    b = _shift_bilinear(a, 1.7, -0.9)
    best_ms = float("inf")
    result = None
    for _ in range(3):
        f = ImgFlow(radius=2, levels=5)  # floor(log2 100)-1 = 5
        t0 = time.perf_counter()
        result = f.flow(a, b)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        best_ms = min(best_ms, elapsed_ms)
    assert result is not None and len(result) == 2
    assert best_ms <= 900.0, "10k pixels took %.1f ms (limit 900 ms)" % best_ms
    # 性能夹具本身也是准确的纯平移估计。
    assert math.hypot(result[0] + 1.7, result[1] - 0.9) <= 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
