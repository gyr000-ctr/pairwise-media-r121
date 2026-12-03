"""imghough 包入口。

测试与题面以短名 ``hough`` 引用本包（``hough.Hough``），而验收测试只写
``import imghough`` 却未导入短名。此处做三重兼容，使两种用法都成立：

1. 注册 ``sys.modules['hough']``，使显式 ``import hough`` 可用；
2. 把短名注册到 ``builtins``，使仅 ``import imghough`` 的模块中裸名
   ``hough`` 的查找可以解析（不覆盖已存在的同名第三方模块）；
3. 若任务根目录被加入 ``sys.path``，顶层 ``hough.py`` shim 同样可用。
"""

import builtins
import sys

from .core import *  # noqa: F401,F403
from .core import (
    Hough,
    HoughError,
    ResolutionError,
    PeakCountError,
    InvalidImageError,
)

__all__ = [
    "Hough",
    "HoughError",
    "ResolutionError",
    "PeakCountError",
    "InvalidImageError",
]

_this = sys.modules[__name__]

# 1) 模块别名：支持 `import hough`（不覆盖已存在的同名第三方模块）
if "hough" not in sys.modules:
    sys.modules["hough"] = _this

# 2) builtins 注入：支持仅 `import imghough` 后直接使用短名 hough
if not hasattr(builtins, "hough"):
    builtins.hough = _this
