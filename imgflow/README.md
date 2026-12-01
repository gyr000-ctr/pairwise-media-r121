# imgflow

## 题面（可直接粘贴）

光流（金字塔 Lucas-Kanade + 迭代重加权）。约束：必须构建高斯金字塔并逐层 LK 求解位移，整体位移与暴力最小二乘一致（≤1e-9）；金字塔层数 = floor(log2(min(w,h)))-1（≤1e-12）；迭代必须收敛（残差单调下降，可测）；纯平移场估计误差 ≤0.5 像素；1 万像素不超过 900 ms；非法窗口半径与非法层数可区分报错。 工作目录为仓库内的 imgflow/。 验收：cd imgflow && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgflow && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
