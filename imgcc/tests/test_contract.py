"""imgcc 契约回归测试：覆盖题面全部硬性约束。"""

import random
import time

import pytest

import imgcc
from imgcc.core import ConnectedComp, InvalidAdjacencyError, InvalidImageError


# --------------------------------------------------------------------------- #
# 工具：行主序暴力 BFS 参考实现
# --------------------------------------------------------------------------- #
def bfs_labels(image, mode):
    height = len(image)
    width = len(image[0])
    if mode == 4:
        offsets = ((1, 0), (-1, 0), (0, 1), (0, -1))
    else:
        offsets = (
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        )
    labels = [[0] * width for _ in range(height)]
    next_label = 1
    for r in range(height):
        for c in range(width):
            if image[r][c] == 0 or labels[r][c] != 0:
                continue
            labels[r][c] = next_label
            queue = [(r, c)]
            head = 0
            while head < len(queue):
                cr, cc = queue[head]
                head += 1
                for dr, dc in offsets:
                    nr, nc = cr + dr, cc + dc
                    if (
                        0 <= nr < height
                        and 0 <= nc < width
                        and image[nr][nc] != 0
                        and labels[nr][nc] == 0
                    ):
                        labels[nr][nc] = next_label
                        queue.append((nr, nc))
            next_label += 1
    return labels, next_label - 1


def random_grid(seed, height, width, density=0.5):
    rng = random.Random(seed)
    return [
        [1 if rng.random() < density else 0 for _ in range(width)]
        for _ in range(height)
    ]


GRIDS = [
    [[1, 0], [0, 1]],
    [[1, 1, 0], [0, 1, 0], [1, 0, 1]],
    [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
    [[0, 0], [0, 0]],
    [[1]],
    [[0]],
    [[1, 0, 1, 1, 0, 1]],
    [[1], [0], [1], [1], [0], [1]],
    random_grid(1, 7, 11),
    random_grid(2, 10, 8, density=0.3),
    random_grid(3, 12, 9, density=0.7),
    random_grid(4, 1, 20),
    random_grid(5, 20, 1),
    random_grid(6, 5, 5),
]


# --------------------------------------------------------------------------- #
# 1. 标签与 BFS 完全一致（含行主序归一化顺序）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", (4, 8))
@pytest.mark.parametrize("grid", GRIDS)
def test_labels_match_bfs(grid, mode):
    expected, expected_count = bfs_labels(grid, mode)
    cc = ConnectedComp(mode)
    assert cc.label(grid) == expected
    assert cc.count(grid) == expected_count


def test_labels_normalized_consecutive_from_one():
    grid = random_grid(7, 15, 13, density=0.4)
    for mode in (4, 8):
        labels = ConnectedComp(mode).label(grid)
        used = {v for row in labels for v in row}
        k = max(used)
        assert used == set(range(k + 1))          # 含背景 0
        assert used - {0} == set(range(1, k + 1))  # 前景 1..K 连续
        assert min(used - {0}) == 1


def test_label_items_are_int():
    labels = ConnectedComp(4).label(random_grid(8, 6, 6))
    assert all(isinstance(v, int) for row in labels for v in row)


def test_deterministic_and_no_mutation():
    grid = random_grid(9, 8, 8)
    snapshot = [row[:] for row in grid]
    cc = ConnectedComp(4)
    first = cc.label(grid)
    assert cc.label(grid) == first
    assert grid == snapshot  # 输入不被修改


# --------------------------------------------------------------------------- #
# 2. 4 邻接与 8 邻接结果必须不同（可测）
# --------------------------------------------------------------------------- #
def test_four_and_eight_adjacency_differ():
    diagonal = [[1, 0], [0, 1]]
    assert ConnectedComp(4).count(diagonal) == 2
    assert ConnectedComp(8).count(diagonal) == 1
    assert ConnectedComp(4).label(diagonal) != ConnectedComp(8).label(diagonal)

    # 随机大图上同样可测：8 邻接分量数不超过 4 邻接
    grid = random_grid(10, 20, 20, density=0.45)
    c4 = ConnectedComp(4).count(grid)
    c8 = ConnectedComp(8).count(grid)
    assert c8 < c4


# --------------------------------------------------------------------------- #
# 3. 合并次数解析式：merges = 临时标签种子数 - 最终分量数
# --------------------------------------------------------------------------- #
def test_merges_analytic_identity():
    for grid in GRIDS:
        for mode in (4, 8):
            cc = ConnectedComp(mode)
            labels = cc.label(grid)
            k = max((v for row in labels for v in row), default=0)
            stats = cc.stats()
            assert cc.merges() == stats["merges"]
            # 解析式：每次成功合并恰好减少一个等价类
            assert stats["merges"] == stats["seeds"] - k
            assert stats["count"] == k


def test_merges_known_values():
    # [[1,1,0],[1,1,0],[0,0,1]]：4 邻接下 (0,0) 是左上块唯一的临时标签
    # 种子，(2,2) 是第二个种子；块内后续像素都直接接入同根标签，
    # (2,2) 与主体不相邻 -> merges = seeds(2) - components(2) = 0
    grid = [[1, 1, 0], [1, 1, 0], [0, 0, 1]]
    cc = ConnectedComp(4)
    assert cc.count(grid) == 2
    assert cc.stats()["seeds"] == 2
    assert cc.merges() == 0

    # 8 邻接下 (2,2) 扫描时直接通过 NW 邻居继承标签 1，根本不产生
    # 第二个种子，因此没有合并动作（merges == 0，seeds == 1）
    cc8 = ConnectedComp(8)
    assert cc8.count(grid) == 1
    assert cc8.stats()["seeds"] == 1
    assert cc8.merges() == 0


def test_eight_mode_merge_when_seed_precedes_diagonal_link():
    # (0,0) 先成为种子 1；(0,2) 开始的连通块先以种子 2 生长，
    # 之后 (2,0) 同时挂到标签 1（NW）与标签 2（北），8 邻接下才把
    # 两个等价类合并 —— 证明 8 邻接路径同样会驱动 DSU 合并。
    grid = [
        [1, 0, 1, 0],
        [0, 0, 1, 0],
        [1, 1, 1, 1],
        [0, 0, 0, 0],
    ]
    cc4 = ConnectedComp(4)
    assert cc4.count(grid) == 2
    assert cc4.stats() == {"seeds": 3, "merges": 1, "count": 2}

    cc8 = ConnectedComp(8)
    assert cc8.count(grid) == 2  # 第 4 行全零把左上点与右侧块隔开
    assert cc8.stats() == {"seeds": 3, "merges": 1, "count": 2}


def test_merges_with_multiple_roots():
    # 1 0 1 1：扫描到 (0,2) 时新种子 2；(0,3) 接入标签 2。
    # 第二行把两块桥接：(1,1) 同时邻接标签 1（北）与标签 2（东北），
    # 一次成功合并把两个等价类归一。
    grid = [[1, 0, 1, 1], [1, 1, 1, 0]]
    cc = ConnectedComp(4)
    assert cc.count(grid) == 1
    assert cc.stats() == {"seeds": 2, "merges": 1, "count": 1}

    # 同形 8 邻接：(0,1) 处即通过对角把两个种子合并，同样恰好 1 次
    cc8 = ConnectedComp(8)
    assert cc8.count(grid) == 1
    assert cc8.stats() == {"seeds": 2, "merges": 1, "count": 1}


def test_merges_tracks_latest_run():
    assert ConnectedComp(4).merges() == 0  # 尚未运行
    # 棋盘式两个对角点：2 个种子、2 个分量 -> 0 次合并
    cc = ConnectedComp(4)
    cc.label([[1, 0], [0, 1]])
    assert cc.merges() == 0
    # 8 邻接下后扫描的像素直接继承已有标签，不产生新种子也无合并
    cc8 = imgcc.ConnectedComp(8)
    cc8.label([[1, 0], [0, 1]])
    assert cc8.merges() == 0
    assert cc8.stats()["seeds"] == 1
    # 新一次运行覆盖旧统计：U 形两柱在底行桥接，恰好 1 次合并
    cc.label([[1, 0, 1], [1, 0, 1], [1, 1, 1]])
    assert cc.merges() == 1
    assert cc.stats()["seeds"] == 2


# --------------------------------------------------------------------------- #
# 4. 空图语义：空 [] 非法；全零正尺寸图像返回零矩阵 / 分量 0
# --------------------------------------------------------------------------- #
def test_empty_list_is_invalid_image():
    with pytest.raises(InvalidImageError):
        ConnectedComp(4).label([])


def test_all_zero_image_returns_empty_labels():
    grid = [[0, 0, 0], [0, 0, 0]]
    cc = ConnectedComp(4)
    assert cc.label(grid) == [[0, 0, 0], [0, 0, 0]]
    assert cc.count(grid) == 0
    assert cc.merges() == 0
    assert cc.stats()["seeds"] == 0


# --------------------------------------------------------------------------- #
# 5. 性能：10 万像素 ≤ 600 ms
# --------------------------------------------------------------------------- #
def test_performance_100k_pixels():
    grid = random_grid(11, 316, 317, density=0.45)  # 100172 像素
    cc = ConnectedComp(4)
    start = time.perf_counter()
    labels = cc.label(grid)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert elapsed_ms <= 600
    assert len(labels) == 316 and len(labels[0]) == 317

    # 棋盘格是 DSU 最劣形态之一（大量等价类），同样限时
    checker = [
        [(r + c) % 2 for c in range(200)]
        for r in range(500)
    ]  # 100000 像素
    start = time.perf_counter()
    out = ConnectedComp(8).label(checker)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert elapsed_ms <= 600
    assert len(out) == 500


# --------------------------------------------------------------------------- #
# 6. 非法邻接模式与非法图像可区分报错
# --------------------------------------------------------------------------- #
def test_invalid_adjacency_is_value_error():
    for bad in (5, 0, 1, 3, 6, 7, 9, "4", None):
        with pytest.raises(InvalidAdjacencyError):
            ConnectedComp(bad)


def test_invalid_images_are_value_errors():
    cc = ConnectedComp(4)
    bad_images = [
        [],
        [[]],
        [[1, 0], [1]],          # 行长度不齐
        [[2]],                  # 像素越界
        [[1, -1]],
        [[1, 0.0]],             # 非整数像素
        [["1"]],
        ((1, 0), (0, 1)),       # 顶层必须是 list
        [tuple([1, 0])],        # 行必须是 list
    ]
    for bad in bad_images:
        with pytest.raises(InvalidImageError):
            cc.label(bad)


def test_error_classes_are_distinguishable():
    assert issubclass(InvalidAdjacencyError, ValueError)
    assert issubclass(InvalidImageError, ValueError)
    assert InvalidAdjacencyError is not InvalidImageError

    # 同一调用点可用不同异常类型区分两类错误
    with pytest.raises(ValueError) as exc:
        ConnectedComp(5)
    assert isinstance(exc.value, InvalidAdjacencyError)
    assert not isinstance(exc.value, InvalidImageError)

    with pytest.raises(ValueError) as exc:
        ConnectedComp(4).label([[2]])
    assert isinstance(exc.value, InvalidImageError)
    assert not isinstance(exc.value, InvalidAdjacencyError)


# --------------------------------------------------------------------------- #
# 7. 包级 API 与裸名 shim 均可用
# --------------------------------------------------------------------------- #
def test_public_api_surface():
    assert imgcc.ConnectedComp is ConnectedComp
    assert imgcc.InvalidAdjacencyError is InvalidAdjacencyError
    assert imgcc.InvalidImageError is InvalidImageError

    import connectedcomp

    assert connectedcomp.ConnectedComp is ConnectedComp
    assert connectedcomp.InvalidAdjacencyError is InvalidAdjacencyError
    assert connectedcomp.InvalidImageError is InvalidImageError
    assert connectedcomp.ConnectedComp(8).count([[1, 0], [0, 1]]) == 1


def test_bool_pixels_accepted():
    grid = [[True, False], [False, True]]
    assert ConnectedComp(4).count(grid) == 2
    assert ConnectedComp(8).count(grid) == 1
