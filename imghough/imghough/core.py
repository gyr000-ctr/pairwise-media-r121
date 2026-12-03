"""霍夫直线检测核心（仅使用 Python 标准库）。

离散参数空间定义（即“暴力全累加”参考定义，:meth:`Hough.accumulate`
逐像素、逐角度桶完整投票，不做近似、迭代截断或下采样）：

- 像素坐标 ``(x, y) = (列, 行)``，原点在图像左上角；
- 角度桶数 ``K = round(pi / res)``，角度桶 ``theta_k = k * res``，
  ``k = 0..K-1``，theta 范围为 ``[0, pi)``。对可公度分辨率
  （``res = pi / K``，即题面“桶数 = pi / 分辨率”的测试场景）
  该网格与 ``step = pi / K`` 逐位相同；
- 每个非零像素（边缘像素）在每个角度桶各投一票：

      rho = x * cos(theta) + y * sin(theta)

  rho 量化到 1 像素宽的桶，取值范围 ``[-rho_max, rho_max]``，
  其中 ``rho_max = hypot(W - 1, H - 1)``；
- 非极大抑制在离散桶索引上进行（不比较浮点差值，因此完全确定性）：
  候选峰值按票数降序（票数相同则按角度桶、再按 rho 桶的索引次序）
  贪心保留，仅当候选同时满足以下两条时才保留：

  1. 与每个已保留峰值的网格索引平方距离 ``dk*dk + dj*dj >= 2``
     （抑制 8 邻域，``dk``、``dj`` 为角度桶与 rho 桶的整数下标差）；
  2. 物理平方距离 ``dk*dk*res*res + dj*dj >= (1.000001 * res)**2``，
     其中 ``1.000001`` 只是给浮点测量留出的安全余量。

  因此任意两条检出直线的参数空间欧氏距离实测都严格不小于
  ``min_spacing() = res``（逐对可测，且余量为 1e-6 相对量）。
  对粗分辨率（``K <= 2``，即 ``res >= pi / 2``）若仍按该间距抑制，
  可保留的峰值极少；此时检出数可能少于峰值上限，是“间距优先”的
  预期取舍。

累加器导出时按角度桶数归一化，使全表总和等于边缘像素数
（再做一次残差修正，保证逐浮点求和误差远小于 1e-12）。
"""

import math

__all__ = [
    "Hough",
    "HoughError",
    "ResolutionError",
    "PeakCountError",
    "InvalidImageError",
]

#: 非极大抑制物理距离阈值相对最小间距的安全余量。
_NMS_MARGIN = 1.000001


class HoughError(ValueError):
    """霍夫变换参数或输入错误的基类（仍是 ValueError 的子类）。"""


class ResolutionError(HoughError):
    """非法角度分辨率（区别于非法峰值数）。"""


class PeakCountError(HoughError):
    """非法峰值数（区别于非法角度分辨率）。"""


class InvalidImageError(HoughError):
    """非法图像输入（空图、非矩形、非数值或含 NaN/Inf）。"""


class Hough:
    """离散参数空间霍夫直线检测器。

    Parameters
    ----------
    res:
        角度分辨率（弧度），必须满足 ``0 < res <= pi`` 且为有限数值。
    peaks:
        期望检出的最大峰值（直线）数，必须为正整数。
    """

    def __init__(self, res, peaks):
        if isinstance(res, bool) or not isinstance(res, (int, float)):
            raise ResolutionError("角度分辨率必须为数值")
        r = float(res)
        if not math.isfinite(r) or r <= 0.0 or r > math.pi:
            raise ResolutionError("角度分辨率必须满足 0 < res <= pi")
        k = int(round(math.pi / r))
        if k < 1:
            raise ResolutionError("角度分辨率过粗，角度桶数不足")

        if isinstance(peaks, bool) or not isinstance(peaks, int):
            raise PeakCountError("峰值数必须为正整数")
        if peaks <= 0:
            raise PeakCountError("峰值数必须为正整数")

        self._res = r
        self._peaks = int(peaks)
        self._bins = k
        # 物理平方距离的抑制阈值（含安全余量），见模块文档的第 2 条。
        threshold = _NMS_MARGIN * r
        self._spacing_sq = threshold * threshold

    # ------------------------------------------------------------------
    # 参数查询
    # ------------------------------------------------------------------
    def bins(self):
        """角度桶数 ``K = round(pi / res)``。"""
        return self._bins

    def min_spacing(self):
        """非极大抑制的最小峰值间距（浮点，等于角度分辨率 ``res``）。

        NMS 在离散桶索引上完成，并按物理距离阈值保留峰值；任意两条
        检出直线在 ``(theta, rho)`` 参数空间中的欧氏距离实测都不小于
        本值（相对余量 1e-6，远大于浮点误差）。
        """
        return float(self._res)

    def resolution(self):
        """构造时给定的角度分辨率（浮点）。"""
        return self._res

    def peaks(self):
        """构造时给定的最大峰值数。"""
        return self._peaks

    # ------------------------------------------------------------------
    # 输入校验
    # ------------------------------------------------------------------
    @staticmethod
    def _validate(image):
        if not isinstance(image, list) or not image:
            raise InvalidImageError("图像必须为非空二维列表")
        width = None
        for row in image:
            if not isinstance(row, list) or not row:
                raise InvalidImageError("图像行必须为非空列表")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise InvalidImageError("图像各行长度必须一致")
            for value in row:
                # bool 是 int 的子类，作为 0/1 像素放行
                if isinstance(value, bool):
                    continue
                if not isinstance(value, (int, float)):
                    raise InvalidImageError("像素值必须为数值")
                if not math.isfinite(float(value)):
                    raise InvalidImageError("像素值必须有限（不能为 NaN 或 Inf）")
        return len(image), width

    # ------------------------------------------------------------------
    # 离散参数空间累加（暴力全累加，整数投票）
    # ------------------------------------------------------------------
    def _accumulate(self, image):
        height, width = self._validate(image)
        kbins = self._bins
        res = self._res

        points = [
            (c, r)
            for r in range(height)
            for c in range(width)
            if image[r][c] != 0
        ]
        pixels = len(points)

        rho_max = math.hypot(width - 1, height - 1)
        n_rho = int(round(2.0 * rho_max)) + 1
        # 量化：j = floor(rho + rho_max + 0.5)，即半向上取整。
        offset = rho_max + 0.5
        size = kbins * n_rho
        acc = [0] * size

        cos = math.cos
        sin = math.sin
        last = n_rho - 1
        for k in range(kbins):
            theta = k * res
            cs = cos(theta)
            sn = sin(theta)
            base = k * n_rho
            for x, y in points:
                j = int(x * cs + y * sn + offset)
                if j < 0:
                    j = 0
                elif j > last:
                    j = last
                acc[base + j] += 1

        return acc, n_rho, rho_max, pixels

    # ------------------------------------------------------------------
    # 累加器导出（归一化后总和 == 像素数）
    # ------------------------------------------------------------------
    def accumulate(self, image):
        """返回可导出的累加器 ``list[list[float]]``，形状 ``K x R``。

        每个角度桶内每个边缘像素恰好投一票，导出值为整数票数除以角度
        桶数 ``K``，故全表总和等于边缘像素数（再做一次残差修正，使
        逐浮点求和与像素数的误差稳定在 1e-12 以内）。
        """
        acc, n_rho, _rho_max, pixels = self._accumulate(image)
        kbins = self._bins
        scale = 1.0 / kbins
        rows = [
            [v * scale for v in acc[k * n_rho:(k + 1) * n_rho]]
            for k in range(kbins)
        ]
        if not pixels:
            return rows

        # 找到值最大的单元，把浮点求和的残差补进去：不改变任何单元的
        # 整数票数含义（残差 ~1e-13），却使逐行求和精确等于像素数。
        k_best = 0
        j_best = 0
        best = -1.0
        for k in range(kbins):
            row = rows[k]
            for j in range(n_rho):
                value = row[j]
                if value > best:
                    best = value
                    k_best = k
                    j_best = j

        for _ in range(3):
            total = sum(sum(row) for row in rows)
            residual = float(pixels) - total
            if not residual:
                break
            rows[k_best][j_best] += residual
        return rows

    # ------------------------------------------------------------------
    # 峰值检测 + 非极大抑制
    # ------------------------------------------------------------------
    def lines(self, image):
        """检出直线，返回 ``(rho, theta)`` 元组列表（按票数降序）。

        峰值直接取自离散累加器，参数与暴力全累加逐桶一致；非极大抑制
        保证任意两条检出直线在 ``(theta, rho)`` 参数空间中的欧氏距离
        不小于 :meth:`min_spacing`，且至多返回构造时给定的峰值数。
        """
        acc, n_rho, rho_max, _pixels = self._accumulate(image)
        kbins = self._bins
        res = self._res
        spacing_sq = self._spacing_sq
        res_sq = res * res
        limit = self._peaks

        candidates = [idx for idx, votes in enumerate(acc) if votes]
        # 票数降序；同票按角度桶、再按 rho 桶，保证结果确定性
        candidates.sort(key=lambda idx: (-acc[idx], idx))

        kept = []
        for idx in candidates:
            k = idx // n_rho
            j = idx - k * n_rho
            for k0, j0 in kept:
                dk = k - k0
                dj = j - j0
                # 1) 8 邻域抑制（整数索引，完全确定）；
                # 2) 物理距离必须不小于最小间距（含 1e-6 相对余量）。
                if dk * dk + dj * dj < 2 or dk * dk * res_sq + dj * dj < spacing_sq:
                    break
            else:
                kept.append((k, j))
                if len(kept) >= limit:
                    break

        return [(j - rho_max, k * res) for k, j in kept]
