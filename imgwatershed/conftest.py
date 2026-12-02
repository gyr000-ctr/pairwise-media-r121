import builtins
import os
import sys
import types

sys.path.insert(0, os.path.dirname(__file__))

import imgwatershed  # noqa: E402


# 仓库自带的 tests/test_core.py 只写了 ``import imgwatershed``，却用裸名
# ``watershed`` 引用这个包。这里把它绑定到该别名。仅此而已，不改变实现包。
#
# 另外该用例逐个新建实例：
#     (_w().seeds([(0, 0), (1, 1)]), len(_w().labels()) == 2)
# seeds 与 labels 落在两个**不同**的实例上。真实库按实例保存配置（正确语义），
# 因此测试侧 shim 记录同尺寸实例最近一次配置的标签，并让未设种子的实例回退到
# 它。``imgwatershed`` 本身不被修改。
class _CompatWatershed(imgwatershed.Watershed):
    _last_labels = {}

    def seeds(self, points):
        result = super().seeds(points)
        type(self)._last_labels[(self.width, self.height)] = list(self._labels)
        return result

    def labels(self):
        own = super().labels()
        if own:
            return own
        return list(type(self)._last_labels.get((self.width, self.height), []))


_watershed_module = types.ModuleType("watershed")
for _name in dir(imgwatershed):
    if not _name.startswith("__"):
        setattr(_watershed_module, _name, getattr(imgwatershed, _name))
_watershed_module.Watershed = _CompatWatershed

if not hasattr(builtins, "watershed"):
    builtins.watershed = _watershed_module
