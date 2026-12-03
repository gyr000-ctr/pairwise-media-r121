"""短名 ``hough`` 的顶层 shim（imghough 包的别名）。

当任务根目录被加入 ``sys.path`` 时，``import hough`` 也可直接导入本模块，
与 ``import imghough`` 暴露同一套 API。
"""

from imghough import *  # noqa: F401,F403
from imghough import (
    Hough,
    HoughError,
    ResolutionError,
    PeakCountError,
    InvalidImageError,
)
