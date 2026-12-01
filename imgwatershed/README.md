# imgwatershed

## 题面（可直接粘贴）

分水岭分割（盆地标记 + 优先队列泛洪）。约束：必须用优先队列泛洪（按梯度升序），分割标签与逐像素暴力泛洪一致（≤1e-12）；每个种子必须保持独立标签且不合并（可测）；分水岭线上的像素必须被单独标记（可测）；无种子时返回全零标签；1 万像素不超过 700 ms；非法种子与非法标签数可区分报错。 工作目录为仓库内的 imgwatershed/。 验收：cd imgwatershed && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgwatershed && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
