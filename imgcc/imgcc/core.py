"""imgcc 核心 API：并查集 + 两遍扫描的连通域标记（仅标准库）。"""

__all__ = [
    "ConnectedComp",
    "InvalidAdjacencyError",
    "InvalidImageError",
]


class InvalidAdjacencyError(ValueError):
    """非法邻接模式（仅支持 4 或 8）。"""


class InvalidImageError(ValueError):
    """非法图像（空图、行列不齐、像素非 0/1 等）。"""


class ConnectedComp:
    """基于并查集（DSU）两遍扫描的二值图像连通域标记器。

    第一遍按行主序扫描，为每个前景像素分配临时标签，并通过并查集
    合并相邻临时标签的等价类；第二遍求根并按行主序首次出现顺序把
    标签归一化为从 1 开始的连续整数。
    """

    def __init__(self, mode):
        if mode not in (4, 8):
            raise InvalidAdjacencyError(
                "邻接模式必须为 4 或 8，收到: %r" % (mode,)
            )
        self._mode = mode
        self._merges = 0
        self._seeds = 0
        self._count = 0

    # ------------------------------------------------------------------ #
    # 输入校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_image(image):
        if not isinstance(image, list) or not image:
            raise InvalidImageError("图像必须是非空的二维列表（list of lists）")
        width = None
        for row in image:
            if not isinstance(row, list) or not row:
                raise InvalidImageError("图像的每一行必须是非空列表")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise InvalidImageError("图像各行长度必须一致（矩形图像）")
            for value in row:
                # bool 是 int 子类，True/False 等价于 1/0，允许通过
                if not isinstance(value, int) or value not in (0, 1):
                    raise InvalidImageError(
                        "像素只能取 0 或 1，收到: %r" % (value,)
                    )
        return len(image), width

    # ------------------------------------------------------------------ #
    # 核心算法
    # ------------------------------------------------------------------ #
    def _compute(self, image):
        height, width = self._validate_image(image)
        mode8 = self._mode == 8

        # parent[0] 占位；临时标签从 1 开始，flat 中 0 表示背景
        parent = [0]
        flat = [0] * (height * width)
        seeds = 0
        merges = 0

        def find(x):
            root = x
            while parent[root] != root:
                root = parent[root]
            while parent[x] != x:  # 路径压缩
                nxt = parent[x]
                parent[x] = root
                x = nxt
            return root

        # ---------- 第一遍：分配临时标签 + 并查集合并 ---------- #
        for r in range(height):
            row = image[r]
            base = r * width
            for c in range(width):
                if row[c] == 0:
                    continue
                idx = base + c
                neighbor_labels = []
                # 西（4/8 通用）
                if c > 0:
                    west = flat[idx - 1]
                    if west:
                        neighbor_labels.append(west)
                if r > 0:
                    north_idx = idx - width  # 正上方单元格（同列）
                    # 北（4/8 通用）
                    north = flat[north_idx]
                    if north:
                        neighbor_labels.append(north)
                    if mode8:
                        # 西北
                        if c > 0:
                            nw = flat[north_idx - 1]
                            if nw:
                                neighbor_labels.append(nw)
                        # 东北
                        if c + 1 < width:
                            ne = flat[north_idx + 1]
                            if ne:
                                neighbor_labels.append(ne)

                if not neighbor_labels:
                    # 新临时标签（等价类种子）
                    label = len(parent)
                    parent.append(label)
                    seeds += 1
                    flat[idx] = label
                    continue

                roots = set()
                for label in neighbor_labels:
                    roots.add(find(label))

                if len(roots) == 1:
                    flat[idx] = next(iter(roots))
                else:
                    root0 = min(roots)
                    flat[idx] = root0
                    for rt in roots:
                        if rt != root0:
                            parent[rt] = root0
                            merges += 1  # 一次成功的等价类合并

        # ---------- 第二遍：求根并归一化为 1..K ---------- #
        remap = {}
        result = [[0] * width for _ in range(height)]
        next_label = 1
        for r in range(height):
            out_row = result[r]
            base = r * width
            for c in range(width):
                provisional = flat[base + c]
                if provisional == 0:
                    continue
                root = find(provisional)
                normalized = remap.get(root)
                if normalized is None:
                    normalized = next_label
                    remap[root] = normalized
                    next_label += 1
                out_row[c] = normalized

        component_count = len(remap)
        self._seeds = seeds
        self._merges = merges
        self._count = component_count
        return result, component_count, merges

    # ------------------------------------------------------------------ #
    # 公开 API
    # ------------------------------------------------------------------ #
    def label(self, image):
        """返回归一化标签矩阵（背景 0，前景标签 1..K 连续）。"""
        result, _, _ = self._compute(image)
        return result

    def labels(self, image):
        """label 的别名，返回标签矩阵。"""
        return self.label(image)

    def count(self, image):
        """返回连通域数量。"""
        _, component_count, _ = self._compute(image)
        return component_count

    def merges(self):
        """返回最近一次运行中并查集的成功合并次数。"""
        return self._merges

    def stats(self):
        """返回最近一次运行的统计：临时标签种子数、合并次数、分量数。"""
        return {
            "seeds": self._seeds,
            "merges": self._merges,
            "count": self._count,
        }
