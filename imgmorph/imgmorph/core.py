"""imgmorph 核心：可分离形态学运算 + 距离变换（仅使用 Python 标准库）。

实现要点
--------
- 矩形结构元：膨胀/腐蚀严格拆分为「水平一维滑动窗口极值 + 垂直一维滑动窗口
  极值」两个可分离通道，结果与二维全核嵌套循环逐元素一致（极值只做比较，
  不含算术，误差为 0）。
- 非矩形结构元：可分离性不成立，退化为「一维逐行」——对结构元的每一活动行
  分别做一维极值，再逐元素合并；``self.separable`` / ``self.last_mode`` 可测。
- 开运算 / 闭运算基于同一结构元的膨胀腐蚀复合，满足幂等。
- 距离变换支持棋盘距离（Chebyshev，两遍扫描）与欧氏距离（Felzenszwalb
  一维平方距离变换，行列分离，O(N)）。
- 所有非法输入抛出带可区分信息的 ``ValueError``。
"""

from collections import deque
import math

__all__ = ["Morph"]

# 距离变换里“无穷远”的有限替身（远大于图像内任何真实距离即可）
_INF = 10 ** 12


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _validate_kernel_size(value, name):
    """核尺寸校验：width / height 的报错信息可区分。"""
    if not _is_int(value) or value <= 0:
        raise ValueError(
            "illegal kernel %s: must be a positive integer, got %r" % (name, value)
        )
    return value


def _validate_image(image):
    """图像校验：非空、矩形、元素为有限数值。返回 (rows, cols)。"""
    if not isinstance(image, list) or len(image) == 0:
        raise ValueError("illegal image: expected a non-empty 2D list of numbers")
    rows = len(image)
    cols = None
    for r, row in enumerate(image):
        if not isinstance(row, list) or len(row) == 0:
            raise ValueError("illegal image: row %d is not a non-empty list" % r)
        if cols is None:
            cols = len(row)
        elif len(row) != cols:
            raise ValueError("illegal image: rows have inconsistent lengths")
        for c, v in enumerate(row):
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise ValueError(
                    "illegal image: value at (%d,%d) is not numeric" % (r, c)
                )
            if math.isnan(v):
                raise ValueError(
                    "illegal image: value at (%d,%d) is NaN" % (r, c)
                )
            if math.isinf(v):
                raise ValueError(
                    "illegal image: value at (%d,%d) is infinite" % (r, c)
                )
    return rows, cols


def _window_extrema(line, left, right, want_max):
    """一维滑动窗口极值（单调双端队列，O(n)）。

    输出 ``out[i]`` 为 ``line[i-left .. i+right]`` 中落在合法下标范围内
    的极值；``left``、``right`` 为锚点向左、向右覆盖的格点数。膨胀取
    max（``want_max=True``），腐蚀取 min。

    对每个输出位置 i，先把窗口右端 ``i+right`` 之前的新元素入队，再弹出
    左端 ``i-left`` 之外的过期元素，队首即窗口极值。
    """
    n = len(line)
    dq = deque()
    out = [0.0] * n
    added = -1  # 已入队的最大下标
    for i in range(n):
        high = min(n - 1, i + right)
        for j in range(added + 1, high + 1):
            x = line[j]
            if want_max:
                while dq and line[dq[-1]] <= x:
                    dq.pop()
            else:
                while dq and line[dq[-1]] >= x:
                    dq.pop()
            dq.append(j)
        added = high
        low = i - left
        while dq and dq[0] < low:
            dq.popleft()
        out[i] = float(line[dq[0]])
    return out


def _offsets_extrema(line, offsets, want_max):
    """任意偏移集合上的一维极值（非矩形核逐行退化时使用）。

    对每个输出位置 ``i``，在 ``line[i+o]``（o 取自 offsets、且越界者跳过）
    之中取极值；无任何合法邻居时返回 ``None``，由调用方处理。
    """
    n = len(line)
    out = [None] * n
    for i in range(n):
        best = None
        for o in offsets:
            j = i + o
            if 0 <= j < n:
                v = line[j]
                if best is None or (v > best if want_max else v < best):
                    best = v
        if best is not None:
            out[i] = float(best)
    return out


def _edt_1d(f):
    """Felzenszwalb 一维平方距离变换。

    输入 ``f`` 为各格点的初始平方代价（背景点为 0，前景点为 _INF），
    返回 ``d[i] = min_q (f[q] + (i-q)^2)``，O(n)。
    """
    n = len(f)
    v = [0] * n          # 下包络抛物线段对应的源点
    z = [0.0] * (n + 1)  # 相邻抛物线段的分界
    k = 0
    v[0] = 0
    z[0] = float("-inf")
    z[1] = float("inf")
    for q in range(1, n):
        fq = f[q] + q * q
        # s 为第 q 段与当前末段的交点
        s = (fq - (f[v[k]] + v[k] * v[k])) / (2 * (q - v[k]))
        while s <= z[k]:
            k -= 1
            s = (fq - (f[v[k]] + v[k] * v[k])) / (2 * (q - v[k]))
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = float("inf")
    d = [0] * n
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d[q] = (q - v[k]) ** 2 + f[v[k]]
    return d


class Morph:
    """灰度形态学算子与二值距离变换。

    Parameters
    ----------
    w, h:
        结构元宽 / 高（正整数），默认结构元为 ``h`` 行 ``w`` 列的全 1 矩形。
    kernel:
        可选的自定义结构元（``h`` 行 ``w`` 列、元素为 0/1 的二维列表）。
        全 1 时走可分离双通道；否则退化为一维逐行处理。锚点（中心格）
        必须为活动格，否则抛出 ``ValueError``。
    """

    def __init__(self, w, h, kernel=None):
        self.kernel_w = _validate_kernel_size(w, "width")
        self.kernel_h = _validate_kernel_size(h, "height")
        if kernel is None:
            kernel = [[1] * self.kernel_w for _ in range(self.kernel_h)]
        self.kernel = self._validate_kernel(kernel)
        # 锚点：奇数尺寸取正中；偶数尺寸取“上/左”格点，保证锚点（原点）
        # 属于结构元 B，从而反射 B̌ 定义良好、膨胀/腐蚀对偶与开闭幂等成立。
        self.cx = (self.kernel_w - 1) // 2
        self.cy = (self.kernel_h - 1) // 2
        if not self.kernel[self.cy][self.cx]:
            raise ValueError(
                "illegal kernel: anchor cell (%d,%d) must be active" % (self.cy, self.cx)
            )
        # 可分离性：矩形（全 1）核成立，其余退化为一维逐行
        self.separable = all(all(row) for row in self.kernel)
        # 每个核活动行 -> (行偏移 dy, 该行活动列偏移列表)
        self._row_offsets = []
        # 反射核 B̌（活动点关于“原点=锚点”取镜像，偏移整体取负）的同样信息，
        # 用于对偶腐蚀 ε_B(f)(x)=min_b f(x-b)
        self._row_offsets_reflected = []
        for dy, row in enumerate(self.kernel):
            offs = [dx - self.cx for dx, v in enumerate(row) if v]
            if offs:
                self._row_offsets.append((dy - self.cy, offs))
                self._row_offsets_reflected.append(
                    (self.cy - dy, [self.cx - dx for dx, v in enumerate(row) if v])
                )
        # 最近一次形态学运算采用的实现通道，便于测试观测
        self.last_mode = None

    # ------------------------------------------------------------------ #
    # 校验辅助
    # ------------------------------------------------------------------ #
    def _validate_kernel(self, kernel):
        if not isinstance(kernel, list) or len(kernel) != self.kernel_h:
            raise ValueError(
                "illegal kernel: expected %d rows, got %r"
                % (self.kernel_h, len(kernel) if isinstance(kernel, list) else kernel)
            )
        normalized = []
        for r, row in enumerate(kernel):
            if not isinstance(row, list) or len(row) != self.kernel_w:
                raise ValueError(
                    "illegal kernel: row %d must have %d entries" % (r, self.kernel_w)
                )
            nr = []
            for v in row:
                if isinstance(v, bool):
                    nr.append(1 if v else 0)
                elif isinstance(v, int) and v in (0, 1):
                    nr.append(v)
                else:
                    raise ValueError("illegal kernel: entries must be 0 or 1")
            normalized.append(tuple(nr))
        return tuple(normalized)

    @staticmethod
    def _validate_n(n, op="operation"):
        if not _is_int(n) or n < 1:
            kind = "non-integer" if not _is_int(n) else "non-positive"
            raise ValueError(
                "illegal n for %s: %s iterations, must be a positive integer, got %r"
                % (op, kind, n)
            )

    # ------------------------------------------------------------------ #
    # 三条实现通道
    # ------------------------------------------------------------------ #
    def _apply_separable(self, img, want_max, reflected=False):
        """矩形核：水平一维极值 -> 垂直一维极值（可分离结构元）。

        膨胀 ``δ_B(f)(x)=max_b f(x+b)`` 的锚点窗口为
        ``[i-cx, i+(w-1-cx)]``（垂直方向同理），边界截断到合法下标，与
        二维全核逐邻域比较完全一致。反射腐蚀 ``ε_B(f)(x)=min_b f(x-b)``
        的源点偏移取负，窗口变为 ``[i-(w-1-cx), i+cx]``（左右互换）。
        """
        if reflected:
            # f(x-b)：列偏移为 -(dx-cx)=cx-dx。dx 取 0..w-1，故偏移范围
            # [cx-(w-1), cx]，即左覆盖 w-1-cx 个、右覆盖 cx 个；行同理。
            left_x, right_x = self.kernel_w - 1 - self.cx, self.cx
            left_y, right_y = self.kernel_h - 1 - self.cy, self.cy
        else:
            left_x, right_x = self.cx, self.kernel_w - 1 - self.cx
            left_y, right_y = self.cy, self.kernel_h - 1 - self.cy
        # 通道 1：逐行水平一维窗口
        tmp = [_window_extrema(row, left_x, right_x, want_max) for row in img]
        height = len(tmp)
        width = len(tmp[0])
        out = [[0.0] * width for _ in range(height)]
        # 通道 2：逐列垂直一维窗口
        for c in range(width):
            col = [tmp[r][c] for r in range(height)]
            filtered = _window_extrema(col, left_y, right_y, want_max)
            for r in range(height):
                out[r][c] = filtered[r]
        return out

    def _apply_rowwise(self, img, want_max, reflected=False):
        """非矩形核退化：对核的每个活动行各做一维极值，再逐元素合并。

        ``reflected=True`` 时使用反射核 B̌（活动点关于锚点镜像：
        偏移 (dy,dx) -> (-dy,-dx)），用于与膨胀对偶的腐蚀。
        """
        height = len(img)
        width = len(img[0])
        neutral = float("-inf") if want_max else float("inf")
        out = [[neutral] * width for _ in range(height)]
        row_offsets = self._row_offsets_reflected if reflected else self._row_offsets
        for dy, offsets in row_offsets:
            for r in range(height):
                src_r = r + dy
                if not 0 <= src_r < height:
                    continue
                partial = _offsets_extrema(img[src_r], offsets, want_max)
                dst = out[r]
                if want_max:
                    for c, v in enumerate(partial):
                        if v is not None and v > dst[c]:
                            dst[c] = v
                else:
                    for c, v in enumerate(partial):
                        if v is not None and v < dst[c]:
                            dst[c] = v
        return out

    def _apply_full(self, img, want_max, reflected=False):
        """二维全核参考实现（嵌套循环），用于等价性对照测试。

        ``reflected=True`` 时遍历结构元反射后的活动格点。
        """
        height = len(img)
        width = len(img[0])
        neutral = float("-inf") if want_max else float("inf")
        out = [[neutral] * width for _ in range(height)]
        for r in range(height):
            for c in range(width):
                best = neutral
                for dy, row in enumerate(self.kernel):
                    for dx, active in enumerate(row):
                        if not active:
                            continue
                        if reflected:
                            # 腐蚀读 f(x - offset_B(b))：offset_B=(dy-cy,dx-cx)，
                            # 反射后取负偏移，即源点 src = x + (cy-dy, cx-dx)。
                            shift_r = self.cy - dy
                            shift_c = self.cx - dx
                        else:
                            shift_r = dy - self.cy
                            shift_c = dx - self.cx
                        src_r = r + shift_r
                        src_c = c + shift_c
                        if 0 <= src_r < height and 0 <= src_c < width:
                            v = img[src_r][src_c]
                            if want_max:
                                if v > best:
                                    best = v
                            elif v < best:
                                best = v
                out[r][c] = float(best)
        return out

    def _apply(self, img, want_max, reflected=False):
        if self.separable:
            self.last_mode = "separable"
            return self._apply_separable(img, want_max, reflected)
        self.last_mode = "rowwise"
        return self._apply_rowwise(img, want_max, reflected)

    # ------------------------------------------------------------------ #
    # 公开 API：膨胀 / 腐蚀 / 开 / 闭
    # ------------------------------------------------------------------ #
    def dilate(self, image, n=1):
        """灰度膨胀；``n`` 为迭代次数（正整数），不修改输入图像。

        矩形核走水平/垂直两个一维可分离通道；非矩形核退化为一维逐行。
        """
        self._validate_n(n, "dilate")
        _validate_image(image)
        work = [[float(v) for v in row] for row in image]
        for _ in range(n):
            work = self._apply(work, True)
        return work

    def erode(self, image, n=1):
        """灰度腐蚀（反射结构元约定）``ε_B(f)(x) = min_{b in B} f(x-b)``。

        遍历结构元反射 B̌ 的活动点取最小值：矩形核仍走水平/垂直两个一维
        可分离通道（窗口左右覆盖互换），非矩形核退化为一维逐行。该约定与
        同核膨胀互为对偶，复合得到的开/闭运算对任意形状/尺寸的核严格幂等。
        ``n`` 为迭代次数（正整数），不修改输入图像。
        """
        self._validate_n(n, "erode")
        _validate_image(image)
        work = [[float(v) for v in row] for row in image]
        for _ in range(n):
            work = self._apply(work, False, reflected=True)
        return work

    def open(self, image):
        """开运算 = 先腐蚀（B̌）后膨胀（B），严格幂等。"""
        _validate_image(image)
        return self.dilate(self.erode(image))

    def close(self, image):
        """闭运算 = 先膨胀（B）后腐蚀（B̌），严格幂等。"""
        _validate_image(image)
        return self.erode(self.dilate(image))

    def dilate_full(self, image):
        """二维全核膨胀参考实现，供可分离结果对照（可测）。"""
        _validate_image(image)
        work = [[float(v) for v in row] for row in image]
        self.last_mode = "full"
        return self._apply_full(work, True)

    def erode_full(self, image):
        """二维全核反射腐蚀参考实现，供可分离结果对照（可测）。"""
        _validate_image(image)
        work = [[float(v) for v in row] for row in image]
        self.last_mode = "full"
        return self._apply_full(work, False, reflected=True)

    # ------------------------------------------------------------------ #
    # 距离变换
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize_metric(metric):
        aliases = {
            "euclidean": "euclidean",
            "euclid": "euclidean",
            "l2": "euclidean",
            "chessboard": "chessboard",
            "chebyshev": "chessboard",
            "linf": "chessboard",
            "l_inf": "chessboard",
        }
        if not isinstance(metric, str) or metric not in aliases:
            raise ValueError(
                "illegal metric: expected 'euclidean' or 'chessboard', got %r" % (metric,)
            )
        return aliases[metric]

    def _distance_chessboard(self, is_bg):
        height = len(is_bg)
        width = len(is_bg[0])
        dist = [[0 if is_bg[r][c] else _INF for c in range(width)] for r in range(height)]
        # 前向扫描：上一行（含对角）+ 左侧邻居
        for r in range(height):
            for c in range(width):
                if dist[r][c] == 0:
                    continue
                best = dist[r][c]
                if r > 0:
                    up = r - 1
                    if c > 0 and dist[up][c - 1] + 1 < best:
                        best = dist[up][c - 1] + 1
                    if dist[up][c] + 1 < best:
                        best = dist[up][c] + 1
                    if c + 1 < width and dist[up][c + 1] + 1 < best:
                        best = dist[up][c + 1] + 1
                if c > 0 and dist[r][c - 1] + 1 < best:
                    best = dist[r][c - 1] + 1
                dist[r][c] = best
        # 反向扫描：下一行（含对角）+ 右侧邻居
        for r in range(height - 1, -1, -1):
            for c in range(width - 1, -1, -1):
                if dist[r][c] == 0:
                    continue
                best = dist[r][c]
                if r + 1 < height:
                    down = r + 1
                    if c > 0 and dist[down][c - 1] + 1 < best:
                        best = dist[down][c - 1] + 1
                    if dist[down][c] + 1 < best:
                        best = dist[down][c] + 1
                    if c + 1 < width and dist[down][c + 1] + 1 < best:
                        best = dist[down][c + 1] + 1
                if c + 1 < width and dist[r][c + 1] + 1 < best:
                    best = dist[r][c + 1] + 1
                dist[r][c] = best
        return [[float(v) for v in row] for row in dist]

    def _distance_euclidean(self, is_bg):
        height = len(is_bg)
        width = len(is_bg[0])
        # 初始平方代价：背景 0，前景 _INF
        sq = [[0 if is_bg[r][c] else _INF for c in range(width)] for r in range(height)]
        # 行方向一维平方距离变换
        for r in range(height):
            sq[r] = _edt_1d(sq[r])
        # 列方向一维平方距离变换，再开平方
        out = [[0.0] * width for _ in range(height)]
        for c in range(width):
            col = [sq[r][c] for r in range(height)]
            filtered = _edt_1d(col)
            for r in range(height):
                out[r][c] = math.sqrt(filtered[r])
        return out

    def distance(self, image, metric="euclidean"):
        """二值图像距离变换。

        值 ``<= 0`` 的像素视为背景（距离源），其余为前景。
        ``metric`` 取 ``"euclidean"``（默认）或 ``"chessboard"``。
        返回与输入同尺寸的 ``list[list[float]]``。
        """
        _validate_image(image)
        mode = self._normalize_metric(metric)
        is_bg = [[(v <= 0.0) for v in row] for row in image]
        if mode == "chessboard":
            return self._distance_chessboard(is_bg)
        return self._distance_euclidean(is_bg)

    def distance_euclidean(self, image):
        """欧氏距离变换（``distance(image, "euclidean")`` 的便捷方法）。"""
        return self.distance(image, "euclidean")

    def distance_chessboard(self, image):
        """棋盘距离变换（``distance(image, "chessboard")`` 的便捷方法）。"""
        return self.distance(image, "chessboard")
