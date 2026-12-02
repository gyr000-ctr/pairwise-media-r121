"""imgwatershed 核心 API（仅标准库）。

基于标记（seed）的分水岭分割：以 ``heapq`` 优先队列按高程值升序泛洪。

语义约定
--------
* 种子点写成 ``(x, y)`` 或 ``(x, y, label)``；未给标签时按种子顺序分配
  1、2、3…（显式标签占用的值会被跳过）。
* 每个种子保持自己独立、互不合并的标签；种子像素永不被其他盆地覆盖。
* 两个或更多不同盆地同时到达的像素记为分水岭线，在输出中标记为 ``0``，
  并由 :meth:`watershed_pixels` 单独列出。
* 没有种子时 :meth:`run` 返回全零标签图，:meth:`labels` 返回空列表。
* 优先队列键为 ``(高程值, 光栅索引)``，与“逐像素暴力泛洪：每次在所有
  与已标记像素相邻的未标记像素中取高程最小者（同值取行优先）”完全一致。
* 种子坐标非法抛 :class:`InvalidSeedError`，标签数非法抛
  :class:`InvalidLabelCountError`，二者互不为子类且都是 ``ValueError``。
"""

from __future__ import annotations

import heapq
import math

__all__ = [
    "Watershed",
    "WatershedError",
    "InvalidSeedError",
    "InvalidLabelCountError",
    # 兼容别名
    "SeedError",
    "LabelCountError",
]

# 分水岭线 / 无标签像素在输出中的取值。
WATERSHED = 0

_UNLABELED = 0
_LINE = -1

# 四邻域。
_NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class WatershedError(ValueError):
    """分水岭参数错误的基类。"""


class InvalidSeedError(WatershedError):
    """种子坐标非法（越界、类型错误、或重复）。"""


class InvalidLabelCountError(WatershedError):
    """标签数非法（数量不可满足或显式标签重复）。"""


# 兼容别名：语义相同的错误类型名。
SeedError = InvalidSeedError
LabelCountError = InvalidLabelCountError


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


class Watershed:
    """矩形高程图上的标记控制分水岭分割。"""

    def __init__(self, w, h):
        """构造一个 ``w`` 列、``h`` 行的分割器。"""
        if not _is_int(w) or not _is_int(h):
            raise ValueError("w and h must be integers")
        if w <= 0 or h <= 0:
            raise ValueError("w and h must be positive")
        self.width = w
        self.height = h
        self._seed_data = None  # [(x, y, label), ...]
        self._labels = []       # 每个种子一个标签，按种子顺序
        self._line = []         # 上次 run 得到的分水岭线像素 [(x, y), ...]

    # ------------------------------------------------------------ 配置 API
    def seeds(self, points):
        """安装种子，返回 ``True``。

        ``points`` 由 ``(x, y)`` 或 ``(x, y, label)`` 组成，必须非空。
        """
        if points is None:
            raise InvalidSeedError("seed collection must not be None")
        try:
            raw = list(points)
        except TypeError:
            raise InvalidSeedError("seed collection must be iterable") from None

        if not raw:
            raise InvalidSeedError("at least one seed is required")

        w, h = self.width, self.height
        capacity = w * h

        parsed = []
        seen_xy = set()
        explicit_set = set()

        for point in raw:
            try:
                plen = len(point)
            except TypeError:
                raise InvalidSeedError("each seed must be a sequence") from None
            if plen not in (2, 3):
                raise InvalidSeedError("each seed must be (x, y) or (x, y, label)")
            x, y = point[0], point[1]
            if not _is_int(x) or not _is_int(y):
                raise InvalidSeedError("seed coordinates must be integers")
            if not (0 <= x < w and 0 <= y < h):
                raise InvalidSeedError(
                    "seed (%r, %r) is outside the %dx%d image" % (x, y, w, h)
                )
            if (x, y) in seen_xy:
                raise InvalidSeedError("duplicate seed at (%d, %d)" % (x, y))
            seen_xy.add((x, y))

            label = None
            if plen == 3:
                label = point[2]
                if not _is_int(label) or label <= 0:
                    raise InvalidLabelCountError(
                        "explicit labels must be positive integers"
                    )
                if label in explicit_set:
                    raise InvalidLabelCountError("duplicate label %d" % label)
                explicit_set.add(label)
            parsed.append((x, y, label))

        if len(parsed) > capacity:
            raise InvalidLabelCountError(
                "cannot assign %d distinct labels to %d pixels"
                % (len(parsed), capacity)
            )

        # 为未指定标签的种子分配互不冲突的独立标签。
        used = set(explicit_set)
        next_label = 1
        seed_data = []
        label_list = []
        for x, y, label in parsed:
            if label is None:
                while next_label in used:
                    next_label += 1
                label = next_label
                used.add(label)
                next_label += 1
            seed_data.append((x, y, label))
            label_list.append(label)

        self._seed_data = seed_data
        self._labels = label_list
        self._line = []
        return True

    def labels(self):
        """返回每个种子的独立标签，按种子顺序。"""
        return list(self._labels)

    def watershed_pixels(self):
        """返回最近一次分割的分水岭线像素 ``[(x, y), ...]``。"""
        return list(self._line)

    # ------------------------------------------------------------ 执行 API
    def run(self, image):
        """从已安装的种子出发泛洪，返回二维整数标签图。

        区域标签从 1 开始；分水岭线像素记为 ``0``。无种子时全为 ``0``。
        """
        w, h = self.width, self.height
        values = self._validate_image(image)

        if not self._seed_data:
            self._line = []
            return [[WATERSHED] * w for _ in range(h)]

        label_map = [_UNLABELED] * (w * h)
        for x, y, label in self._seed_data:
            label_map[y * w + x] = label

        # 优先队列：键 (高程值, 光栅索引)，升序。in_heap 防止重复入队。
        in_heap = bytearray(w * h)
        heap = []
        push = heapq.heappush
        pop = heapq.heappop

        # 所有种子的四邻域构成初始前沿。
        for x, y, _label in self._seed_data:
            base = y * w
            if x > 0:
                i = base + x - 1
                if label_map[i] == _UNLABELED and not in_heap[i]:
                    in_heap[i] = 1
                    push(heap, (values[i], i))
            if x + 1 < w:
                i = base + x + 1
                if label_map[i] == _UNLABELED and not in_heap[i]:
                    in_heap[i] = 1
                    push(heap, (values[i], i))
            if y > 0:
                i = base - w + x
                if label_map[i] == _UNLABELED and not in_heap[i]:
                    in_heap[i] = 1
                    push(heap, (values[i], i))
            if y + 1 < h:
                i = base + w + x
                if label_map[i] == _UNLABELED and not in_heap[i]:
                    in_heap[i] = 1
                    push(heap, (values[i], i))

        while heap:
            _value, i = pop(heap)
            if label_map[i] != _UNLABELED:
                continue  # 已被其它波前或分水岭线占据。

            y, x = divmod(i, w)
            region = _UNLABELED
            conflict = False

            # 统计已标记邻域：恰一个盆地则继承，两个及以上则成为分水岭线。
            if x > 0:
                other = label_map[i - 1]
                if other > 0:
                    region = other
            if x + 1 < w:
                other = label_map[i + 1]
                if other > 0:
                    if region == _UNLABELED:
                        region = other
                    elif other != region:
                        conflict = True
            if not conflict and y > 0:
                other = label_map[i - w]
                if other > 0:
                    if region == _UNLABELED:
                        region = other
                    elif other != region:
                        conflict = True
            if not conflict and y + 1 < h:
                other = label_map[i + w]
                if other > 0:
                    if region == _UNLABELED:
                        region = other
                    elif other != region:
                        conflict = True

            if conflict:
                label_map[i] = _LINE
                continue

            if region == _UNLABELED:
                # 只与分水岭线相邻，暴力泛洪同样不可达。
                continue

            label_map[i] = region

            if x > 0:
                j = i - 1
                if label_map[j] == _UNLABELED and not in_heap[j]:
                    in_heap[j] = 1
                    push(heap, (values[j], j))
            if x + 1 < w:
                j = i + 1
                if label_map[j] == _UNLABELED and not in_heap[j]:
                    in_heap[j] = 1
                    push(heap, (values[j], j))
            if y > 0:
                j = i - w
                if label_map[j] == _UNLABELED and not in_heap[j]:
                    in_heap[j] = 1
                    push(heap, (values[j], j))
            if y + 1 < h:
                j = i + w
                if label_map[j] == _UNLABELED and not in_heap[j]:
                    in_heap[j] = 1
                    push(heap, (values[j], j))

        self._line = [(i % w, i // w) for i, v in enumerate(label_map) if v == _LINE]

        return [
            [
                WATERSHED if label_map[y * w + x] < 0 else label_map[y * w + x]
                for x in range(w)
            ]
            for y in range(h)
        ]

    # ------------------------------------------------------------ 辅助函数
    def _validate_image(self, image):
        """校验形状与数值，返回扁平化的有限浮点列表。"""
        w, h = self.width, self.height
        if image is None:
            raise ValueError("image must not be None")
        try:
            rows = list(image)
        except TypeError:
            raise ValueError("image must be a 2-D sequence") from None
        if not rows:
            raise ValueError("image must not be empty")
        if len(rows) != h:
            raise ValueError("image has %d rows, expected %d" % (len(rows), h))

        values = [0.0] * (w * h)
        for y, row in enumerate(rows):
            try:
                row_len = len(row)
            except TypeError:
                raise ValueError("image rows must be sequences") from None
            if row_len != w:
                raise ValueError(
                    "image row %d has %d values, expected %d" % (y, row_len, w)
                )
            base = y * w
            for x, value in enumerate(row):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError("image values must be real numbers")
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError(
                        "image values must be finite (found %r at (%d, %d))"
                        % (value, x, y)
                    )
                values[base + x] = value
        return values
