"""imgflow 核心 API（初始未实现，仅标准库）。"""


class ImgFlow:
    def __init__(self, radius, levels):
        """构造"""
        raise NotImplementedError

    def flow(self, a, b):
        """光流"""
        raise NotImplementedError

    def error(self, a, b):
        """残差"""
        raise NotImplementedError
