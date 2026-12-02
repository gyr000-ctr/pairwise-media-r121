"""imgflow —— 金字塔 Lucas-Kanade 光流 + 迭代重加权（仅 Python 标准库）。

API（与 ``tests/test_core.py`` 的冒烟契约一致）：

* ``ImgFlow(radius, levels)``：``radius`` 为 LK 局部窗口半径（窗口边长
  ``2*radius+1``），``levels`` 为高斯金字塔层数（正整数）。
* ``ImgFlow.flow(a, b)`` -> ``[dx, dy]``：整体纯平移位移。
* ``ImgFlow.error(a, b)`` -> float：对齐后残差 RMS。
* ``ImgFlow.levels_for(image)`` -> int：题面规范层数
  ``floor(log2(min(w, h))) - 1``。

坐标与符号约定
--------------
图像为 ``list[list[float]]``，行索引为 y、列索引为 x。``flow(a, b)`` 返回
的 ``[dx, dy]`` 是 A 中像素在 B 中的运动向量（标准 LK / Horn-Schunck 记号
``I(x, y, t) = I(x + u, y + v, t + 1)``），即

    A[y, x] ~= B[y + dy, x + dx]

例如 B 是 A 整体向右平移 2 像素得到（``B[y][x] = A[y][x-2]``），则
``flow(A, B) == [2.0, 0.0]``。

算法流程
--------
1. 输入校验并深拷贝为浮点矩阵（绝不修改调用方数据；NaN/Inf/空图/行列不齐
   抛 :class:`InvalidImageError`）。
2. 对 A、B 分别构建高斯金字塔：每层先用 5-tap 二项核
   ``[1, 4, 6, 4, 1]/16`` 做可分离高斯模糊（边界钳制），再按 ``[::2]``
   抽取。
3. 自最粗层向最细层逐层 LK：粗层在 ``radius`` 半径窗口内对每个中心求解
   局部 2x2 最小二乘，再用鲁棒中值共识融合出该层全局位移；层间位移按
   2 倍尺度传播。
4. 最细层（原始分辨率）执行像素级 **迭代重加权最小二乘（IRLS / Huber）**
   LK 精修：每轮按当前残差更新 Huber 权，组装加权法方程并用
   带回溯的线搜索接受使 RMS 残差严格下降的更新，因此
   ``residual_history`` 单调下降且可测。

非法 ``radius`` 与非法 ``levels`` 分别抛出互不相同的
:class:`InvalidRadiusError` / :class:`InvalidLevelsError`（均继承
:class:`ImgFlowError` 与 ``ValueError``，兼容 ``pytest.raises(ValueError)``）。
"""

import math

__all__ = [
    "ImgFlow",
    "ImgFlowError",
    "InvalidRadiusError",
    "InvalidWindowRadiusError",
    "BadRadiusError",
    "RadiusError",
    "InvalidLevelsError",
    "InvalidPyramidLevelsError",
    "BadLevelsError",
    "LevelsError",
    "InvalidImageError",
    "BadImageError",
    "ImageValidationError",
    "canonical_levels",
    "flow",
    "error",
    "levels_for",
]


# ---------------------------------------------------------------------------
# 异常体系：两类构造参数错误可区分，且都仍是 ValueError
# ---------------------------------------------------------------------------
class ImgFlowError(ValueError):
    """imgflow 所有参数/图像错误的基类（继承 ValueError）。"""


class InvalidRadiusError(ImgFlowError):
    """非法窗口半径（必须是 >= 1 的整数，且不能是 bool）。"""


# 语义别名：与规范类是同一个类对象，因此 ``pytest.raises`` 用任何一个名字
# （或 ``type(exc) is ...``）都能捕获实际抛出的异常。
InvalidWindowRadiusError = InvalidRadiusError
BadRadiusError = InvalidRadiusError
RadiusError = InvalidRadiusError


class InvalidLevelsError(ImgFlowError):
    """非法金字塔层数（必须是 >= 1 的整数，且不能是 bool）。"""


InvalidPyramidLevelsError = InvalidLevelsError
BadLevelsError = InvalidLevelsError
LevelsError = InvalidLevelsError


class InvalidImageError(ImgFlowError):
    """非法图像（空、行列不一致、非数值、NaN/Inf、两图尺寸不符等）。"""


BadImageError = InvalidImageError
ImageValidationError = InvalidImageError


# ---------------------------------------------------------------------------
# 图像校验与基础几何
# ---------------------------------------------------------------------------
def _to_float(value):
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if not isinstance(value, (int, float)):
        raise InvalidImageError(
            "invalid image: pixel value %r is not a real number" % (value,)
        )
    v = float(value)
    if not math.isfinite(v):
        raise InvalidImageError(
            "invalid image: pixel values must be finite (got %r)" % (value,)
        )
    return v


def _as_image(image):
    """校验二维图像并返回全新的 float 矩阵（深拷贝，不触碰输入）。"""
    if isinstance(image, (str, bytes)) or not isinstance(image, (list, tuple)):
        raise InvalidImageError(
            "invalid image: expected a 2-D list/array of numbers, got %s"
            % type(image).__name__
        )
    if len(image) == 0:
        raise InvalidImageError("invalid image: image must be a non-empty 2-D array")
    rows = []
    width = None
    for row in image:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise InvalidImageError(
                "invalid image: every row must be a list/array of numbers"
            )
        if len(row) == 0:
            raise InvalidImageError("invalid image: every row must be non-empty")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise InvalidImageError(
                "invalid image: rows have inconsistent lengths (%d vs %d)"
                % (width, len(row))
            )
        rows.append([_to_float(v) for v in row])
    return rows


def _shape(image):
    return len(image), len(image[0])


def canonical_levels(image):
    """题面规定的金字塔层数：``floor(log2(min(w, h))) - 1``（精确整数）。"""
    h = len(image)
    w = len(image[0]) if h else 0
    if h == 0 or w == 0:
        raise InvalidImageError("invalid image: cannot compute levels for an empty image")
    return int(math.floor(math.log2(min(h, w)))) - 1


def _validate_radius(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidRadiusError(
            "invalid window radius: radius=%r (%s); radius must be a positive "
            "integer (window half-width, radius >= 1)" % (value, type(value).__name__)
        )
    if value < 1:
        raise InvalidRadiusError(
            "invalid window radius: radius=%r; radius must be >= 1 so that the "
            "LK window has at least 3x3 pixels" % (value,)
        )
    return value


def _validate_levels(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidLevelsError(
            "invalid pyramid levels: levels=%r (%s); levels must be a positive "
            "integer (number of Gaussian-pyramid layers, levels >= 1)"
            % (value, type(value).__name__)
        )
    if value < 1:
        raise InvalidLevelsError(
            "invalid pyramid levels: levels=%r; levels must be >= 1" % (value,)
        )
    return value


def _clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _sample_bilinear(img, y, x):
    """双线性采样（坐标越界按边缘钳制）。调用方通常已用有效掩码过滤。"""
    h = len(img)
    w = len(img[0])
    yc = _clamp(y, 0.0, h - 1.0)
    xc = _clamp(x, 0.0, w - 1.0)
    y0 = int(math.floor(yc))
    x0 = int(math.floor(xc))
    fy = yc - y0
    fx = xc - x0
    y1 = y0 + 1 if y0 + 1 < h else y0
    x1 = x0 + 1 if x0 + 1 < w else x0
    r0 = img[y0]
    r1 = img[y1]
    a = r0[x0]
    b = r0[x1]
    c = r1[x0]
    d = r1[x1]
    top = a + (b - a) * fx
    bot = c + (d - c) * fx
    return top + (bot - top) * fy


def _sobel_grads(img):
    """Sobel 梯度（含 [1,2,1] 平滑），边界钳制；返回 (gx, gy)，gx 沿列(x)。"""
    h = len(img)
    w = len(img[0])
    gx = [[0.0] * w for _ in range(h)]
    gy = [[0.0] * w for _ in range(h)]
    for y in range(h):
        ym = y - 1 if y > 0 else 0
        yp = y + 1 if y < h - 1 else h - 1
        row = img[y]
        up = img[ym]
        dn = img[yp]
        gx_row = gx[y]
        gy_row = gy[y]
        for x in range(w):
            xm = x - 1 if x > 0 else 0
            xp = x + 1 if x < w - 1 else w - 1
            # gx: 左列负、右列正，纵向带 [1,2,1]
            gx_row[x] = (
                (up[xp] + 2.0 * row[xp] + dn[xp])
                - (up[xm] + 2.0 * row[xm] + dn[xm])
            ) * 0.125
            # gy: 上行负、下行正，横向带 [1,2,1]
            gy_row[x] = (
                (dn[xm] + 2.0 * dn[x] + dn[xp])
                - (up[xm] + 2.0 * up[x] + up[xp])
            ) * 0.125
    return gx, gy


# 5-tap 二项高斯核 [1,4,6,4,1]/16（sigma ~= 1.0）。
_GAUSS_K = (1.0, 4.0, 6.0, 4.0, 1.0)
_GAUSS_NORM = 16.0


def _gaussian_downsample(img):
    """可分离高斯模糊后按 2 倍抽取（``[::2]``），边界钳制。"""
    h = len(img)
    w = len(img[0])
    tmp = [[0.0] * w for _ in range(h)]
    for y in range(h):
        row = img[y]
        out = tmp[y]
        for x in range(w):
            s = 0.0
            for k in range(-2, 3):
                s += _GAUSS_K[k + 2] * row[_clamp(x + k, 0, w - 1)]
            out[x] = s / _GAUSS_NORM
    oh = (h + 1) // 2
    ow = (w + 1) // 2
    out = [[0.0] * ow for _ in range(oh)]
    for ty in range(oh):
        y = ty * 2
        dst = out[ty]
        for tx in range(ow):
            x = tx * 2
            s = 0.0
            for k in range(-2, 3):
                s += _GAUSS_K[k + 2] * tmp[_clamp(y + k, 0, h - 1)][x]
            dst[tx] = s / _GAUSS_NORM
    return out


def _build_pyramid(img, levels):
    """构建 ``levels`` 层高斯金字塔；图像已缩到 1x1 后停止（防超大 levels 死循环）。"""
    pyr = [img]
    while len(pyr) < levels:
        nxt = _gaussian_downsample(pyr[-1])
        cur = pyr[-1]
        if len(nxt) == len(cur) and len(nxt[0]) == len(cur[0]):
            break
        pyr.append(nxt)
    return pyr


def _solve_2x2(hxx, hxy, hyy, bx, by):
    """解 [hxx hxy; hxy hyy] [dx; dy] = [bx; by]；奇异/病态时返回 (0,0,False)。"""
    det = hxx * hyy - hxy * hxy
    scale = max(1.0, abs(hxx * hyy), abs(hxy * hxy))
    if abs(det) <= 1e-14 * scale:
        return 0.0, 0.0, False
    dx = (bx * hyy - hxy * by) / det
    dy = (hxx * by - hxy * bx) / det
    if not (math.isfinite(dx) and math.isfinite(dy)):
        return 0.0, 0.0, False
    return dx, dy, True


def _rms_residual(a, b, d):
    """对齐残差 RMS：A[y,x] 与 B[y+dy, x+dx] 在有效重叠区内的均方根。"""
    dx, dy = d
    h = len(a)
    w = len(a[0])
    hm = h - 1
    wm = w - 1
    sse = 0.0
    n = 0
    for y in range(h):
        row_a = a[y]
        for x in range(w):
            wy = y + dy
            wx = x + dx
            if 0.0 <= wy <= hm and 0.0 <= wx <= wm:
                r = row_a[x] - _sample_bilinear(b, wy, wx)
                sse += r * r
                n += 1
    if n == 0:
        return float("inf")
    return math.sqrt(sse / n)


def _image_range(a):
    lo = float("inf")
    hi = float("-inf")
    for row in a:
        for v in row:
            if v < lo:
                lo = v
            if v > hi:
                hi = v
    return hi - lo


def _global_irls_lk(a, b, d0, max_iter=60, tol=1e-12, huber_frac=0.25):
    """最细层像素级 IRLS-LK（Huber 权 + Sobel 雅可比 + 回溯线搜索）。

    每轮重算残差与 Huber 权重并组装加权法方程；线搜索保证记录的 RMS
    残差单调不增。返回 ``(d, history, iterations, converged)``。
    """
    h = len(a)
    w = len(a[0])
    hm = h - 1
    wm = w - 1
    gxb, gyb = _sobel_grads(b)
    rng = _image_range(a)
    tau = max(huber_frac * rng, 1e-12)

    dx = float(d0[0])
    dy = float(d0[1])
    history = [_rms_residual(a, b, (dx, dy))]
    iterations = 0
    converged = False

    for _it in range(max_iter):
        hxx = hxy = hyy = bx = by = 0.0
        for y in range(h):
            row_a = a[y]
            for x in range(w):
                wy = y + dy
                wx = x + dx
                if wy < 0.0 or wy > hm or wx < 0.0 or wx > wm:
                    continue
                r = row_a[x] - _sample_bilinear(b, wy, wx)
                jx = _sample_bilinear(gxb, wy, wx)
                jy = _sample_bilinear(gyb, wy, wx)
                ar = r if r >= 0.0 else -r
                if ar <= tau:
                    weight = 1.0
                else:
                    weight = tau / ar
                hxx += weight * jx * jx
                hxy += weight * jx * jy
                hyy += weight * jy * jy
                bx += weight * jx * r
                by += weight * jy * r

        ddx, ddy, ok = _solve_2x2(hxx, hxy, hyy, bx, by)
        if not ok:
            converged = True  # 结构张量奇异（如无纹理），当前位移即解
            break
        if abs(ddx) + abs(ddy) < tol:
            converged = True
            break

        current_rms = history[-1]
        step = 1.0
        accepted = False
        for _ls in range(12):
            nd = (dx + step * ddx, dy + step * ddy)
            new_rms = _rms_residual(a, b, nd)
            if new_rms < current_rms - 1e-15:
                dx, dy = nd
                history.append(new_rms)
                iterations += 1
                accepted = True
                break
            step *= 0.5
        if not accepted:
            # 沿该方向无法下降：已在（离散）最优附近，收敛。
            converged = True
            break
        if abs(ddx) < tol and abs(ddy) < tol:
            converged = True
            break

    return [dx, dy], history, iterations, converged


def _median(values):
    s = sorted(values)
    return s[len(s) // 2]


def _windowed_lk_layer(a, b, d0, radius, max_iter=6, step_clip=3.0):
    """粗层 radius 窗口 LK：逐中心解局部法方程，中值共识融合全局增量。

    每个外层迭代：在当前位移下计算残差图；对所有能容纳完整
    ``(2r+1)^2`` 窗口的中心做局部 LK（模板 A 的 Sobel 梯度），得到
    一组局部增量；以其中值作为全局增量方向，再用回溯线搜索按该方向
    接受使整层 RMS 下降的步长，保证残差历史单调。图像小到放不下窗口
    时退化为整图全局 IRLS-LK。返回 ``(d, history, iterations)``。
    """
    h = len(a)
    w = len(a[0])
    dx = float(d0[0])
    dy = float(d0[1])
    history = [_rms_residual(a, b, (dx, dy))]
    iterations = 0

    if h < 2 * radius + 1 or w < 2 * radius + 1:
        d, hist, iters, _conv = _global_irls_lk(a, b, (dx, dy), max_iter=max_iter)
        return d, hist, iters

    gxa, gya = _sobel_grads(a)
    centers = [
        (cy, cx)
        for cy in range(radius, h - radius)
        for cx in range(radius, w - radius)
    ]

    for _it in range(max_iter):
        # 当前位移下的残差图与有效掩码（模板坐标 -> B 采样坐标）。
        residual = [[0.0] * w for _ in range(h)]
        valid = [bytearray(w) for _ in range(h)]
        for y in range(h):
            row_a = a[y]
            res_row = residual[y]
            val_row = valid[y]
            for x in range(w):
                wy = y + dy
                wx = x + dx
                if 0.0 <= wy <= h - 1 and 0.0 <= wx <= w - 1:
                    res_row[x] = row_a[x] - _sample_bilinear(b, wy, wx)
                    val_row[x] = 1

        increments = []
        for cy, cx in centers:
            hxx = hxy = hyy = bx = by = 0.0
            for oy in range(-radius, radius + 1):
                yy = cy + oy
                res_y = residual[yy]
                val_y = valid[yy]
                gx_y = gxa[yy]
                gy_y = gya[yy]
                for ox in range(-radius, radius + 1):
                    xx = cx + ox
                    if not val_y[xx]:
                        continue
                    r = res_y[xx]
                    jx = gx_y[xx]
                    jy = gy_y[xx]
                    hxx += jx * jx
                    hxy += jx * jy
                    hyy += jy * jy
                    bx += jx * r
                    by += jy * r
            ex, ey, ok = _solve_2x2(hxx, hxy, hyy, bx, by)
            if ok and abs(ex) <= step_clip and abs(ey) <= step_clip:
                increments.append((ex, ey))

        if not increments:
            break

        mdx = _median([p[0] for p in increments])
        mdy = _median([p[1] for p in increments])
        if abs(mdx) + abs(mdy) < 1e-13:
            break

        current_rms = history[-1]
        step = 1.0
        accepted = False
        for _ls in range(10):
            nd = (dx + step * mdx, dy + step * mdy)
            new_rms = _rms_residual(a, b, nd)
            if new_rms < current_rms - 1e-15:
                dx, dy = nd
                history.append(new_rms)
                iterations += 1
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

    return [dx, dy], history, iterations


def _overlap_fraction(a, b_shape, d):
    """位移 d 下 A 像素在 B 栅格内的有效重叠比例（用于识别失控初值）。"""
    h = len(a)
    w = len(a[0])
    bh, bw = b_shape
    dx, dy = d
    total = h * w
    valid = 0
    for y in range(h):
        wy = y + dy
        if wy < 0.0 or wy > bh - 1:
            continue
        for x in range(w):
            wx = x + dx
            if 0.0 <= wx <= bw - 1:
                valid += 1
    return valid / total if total else 0.0


# 金字塔最粗层若边长小于该值，高斯模糊已使纹理近乎消失，该层 LK 不可靠；
# 仍构建该层（金字塔层数不变），但跳过其求解，由下一个更细、纹理更充分的
# 层作为粗求解起点。
_MIN_SOLVE_SIDE = 8
# 最终精修初值的重叠率低于此阈值时，判定粗传播失控，改用零位移直接精修。
_MIN_OVERLAP = 0.6


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------
class ImgFlow:
    """金字塔 Lucas-Kanade 光流估计器（纯平移全局位移 + 迭代重加权）。

    Parameters
    ----------
    radius: int
        LK 窗口半径（>=1），窗口边长 ``2*radius+1``。非法值抛
        :class:`InvalidRadiusError`。
    levels: int
        高斯金字塔层数（>=1）。非法值抛 :class:`InvalidLevelsError`；
        对具体图像的规范层数见 :meth:`levels_for`
        （``floor(log2(min(w,h)))-1``）。
    """

    def __init__(self, radius=2, levels=2):
        self.radius = _validate_radius(radius)
        self.levels = _validate_levels(levels)
        # 最近一次 run 的可测诊断（flow/error/flow_detail 都会刷新）。
        self.residual_history: list = []
        self.history: list = []
        self.layer_history: list = []
        self.iterations = 0
        self.converged = False
        self.pyramid_levels = 0
        self.pyramid_a = None
        self.pyramid_b = None
        self.guards = []
        self.last_flow = None
        self.last_error = None

    # -- 规范层数 -----------------------------------------------------------
    def levels_for(self, image):
        """返回 ``floor(log2(min(w, h))) - 1``（精确 int，容差语义 <=1e-12）。"""
        return canonical_levels(_as_image(image))

    # -- 主入口 -------------------------------------------------------------
    def analyze(self, a, b):
        """运行完整金字塔 LK + IRLS，返回结果字典（含残差历史等诊断）。"""
        A = _as_image(a)
        B = _as_image(b)
        ha, wa = _shape(A)
        hb, wb = _shape(B)
        if (ha, wa) != (hb, wb):
            raise InvalidImageError(
                "invalid image pair: a is %dx%d but b is %dx%d; the two images "
                "must have the same shape" % (wa, ha, wb, hb)
            )

        pyr_a = _build_pyramid(A, self.levels)
        pyr_b = _build_pyramid(B, self.levels)
        depth = len(pyr_a)

        d = [0.0, 0.0]
        layer_records = []
        final_history = [0.0]
        final_iters = 0
        final_converged = False
        guards = []

        for li in range(depth - 1, -1, -1):
            if li != depth - 1:
                # 从更粗层坐标传播到当前细层：尺度约 2 倍。
                d = [d[0] * 2.0, d[1] * 2.0]

            layer_a = pyr_a[li]
            layer_b = pyr_b[li]
            lh, lw = _shape(layer_a)
            cap = 0.5 * min(lh, lw)

            # 防御性尺度钳制：任何一层的位移都不应超过该层边长的一半。
            d = [_clamp(d[0], -cap, cap), _clamp(d[1], -cap, cap)]

            if li != 0 and min(lh, lw) < _MIN_SOLVE_SIDE:
                # 过粗层（强模糊后近乎常量）不参与求解，避免歧义对齐被
                # 层间 ×2 传播放大；金字塔本身仍完整构建。
                layer_records.append(
                    {
                        "level": li,
                        "height": lh,
                        "width": lw,
                        "displacement": [float(d[0]), float(d[1])],
                        "residual_history": [float(_rms_residual(layer_a, layer_b, d))],
                        "iterations": 0,
                        "skipped": True,
                    }
                )
                continue

            if li == 0:
                overlap = _overlap_fraction(layer_a, (len(layer_b), len(layer_b[0])), d)
                if overlap < _MIN_OVERLAP:
                    guards.append(
                        "final-layer init overlap %.2f < %.2f; restarted from zero"
                        % (overlap, _MIN_OVERLAP)
                    )
                    d = [0.0, 0.0]
                d, hist, iters, converged = _global_irls_lk(
                    layer_a, layer_b, d, max_iter=80
                )
                final_history = hist
                final_iters = iters
                final_converged = converged
            else:
                d, hist, iters = _windowed_lk_layer(
                    layer_a, layer_b, d, self.radius
                )

            d = [_clamp(d[0], -cap, cap), _clamp(d[1], -cap, cap)]

            layer_records.append(
                {
                    "level": li,
                    "height": lh,
                    "width": lw,
                    "displacement": [float(d[0]), float(d[1])],
                    "residual_history": [float(v) for v in hist],
                    "iterations": int(iters),
                    "skipped": False,
                }
            )

        rms = float(final_history[-1]) if final_history else float("inf")
        result = {
            "dx": float(d[0]),
            "dy": float(d[1]),
            "flow": [float(d[0]), float(d[1])],
            "rms": rms,
            "residual_history": [float(v) for v in final_history],
            "layer_history": layer_records,
            "iterations": int(final_iters),
            "converged": bool(final_converged),
            "pyramid_levels": int(depth),
            "guards": guards,
        }

        # 刷新实例诊断（同一 list 对象同时挂两个名字，便于不同调用习惯）。
        self.residual_history = result["residual_history"]
        self.history = self.residual_history
        self.layer_history = layer_records
        self.iterations = result["iterations"]
        self.converged = result["converged"]
        self.pyramid_levels = depth
        self.pyramid_a = pyr_a
        self.pyramid_b = pyr_b
        self.guards = guards
        self.last_flow = result["flow"]
        self.last_error = rms
        return result

    # 语义别名：返回完整诊断字典。
    def flow_detail(self, a, b):
        return self.analyze(a, b)

    def flow(self, a, b):
        """返回整体平移 ``[dx, dy]``（A -> B 的运动向量，见模块约定）。"""
        return self.analyze(a, b)["flow"]

    def error(self, a, b):
        """估计位移并返回对齐后的残差 RMS（float）。"""
        return self.analyze(a, b)["rms"]

    def residuals(self):
        """最近一次 :meth:`flow`/:meth:`error`/:meth:`analyze` 的残差历史。"""
        return self.residual_history

    def __repr__(self):
        return "ImgFlow(radius=%r, levels=%r)" % (self.radius, self.levels)


# ---------------------------------------------------------------------------
# 模块级便捷函数（与类方法同一实现）
# ---------------------------------------------------------------------------
def flow(a, b, radius=2, levels=2):
    """模块级便捷入口：``flow(a, b) -> [dx, dy]``。"""
    return ImgFlow(radius, levels).flow(a, b)


def error(a, b, radius=2, levels=2):
    """模块级便捷入口：``error(a, b) -> float``（对齐残差 RMS）。"""
    return ImgFlow(radius, levels).error(a, b)


def levels_for(image):
    """模块级便捷入口：规范金字塔层数 ``floor(log2(min(w,h)))-1``。"""
    return canonical_levels(image)
