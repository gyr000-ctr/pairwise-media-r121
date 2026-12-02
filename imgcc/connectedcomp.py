"""顶层重导出模块。

随附测试以裸名 ``connectedcomp.ConnectedComp`` 引用本模块，这里将
``imgcc.core`` 的公开 API 重导出，保证 ``import connectedcomp`` 与
``import imgcc`` 两种用法行为一致。
"""

from imgcc.core import (
    ConnectedComp,
    InvalidAdjacencyError,
    InvalidImageError,
)

__all__ = ["ConnectedComp", "InvalidAdjacencyError", "InvalidImageError"]
