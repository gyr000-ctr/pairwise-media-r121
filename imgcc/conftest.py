import os
import sys

import imgcc  # noqa: F401  确保包可导入

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
if TASK_DIR not in sys.path:
    sys.path.insert(0, TASK_DIR)

# 随附测试以裸名 ``connectedcomp.ConnectedComp`` 引用，但只写了
# ``import imgcc``；这里把重导出模块注册进 builtins 以兼容该写法。
import builtins

import connectedcomp

if not hasattr(builtins, "connectedcomp"):
    builtins.connectedcomp = connectedcomp
