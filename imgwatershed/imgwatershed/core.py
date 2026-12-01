"""imgwatershed 核心 API（初始未实现，仅标准库）。"""


class Watershed:
    def __init__(self, w, h):
        """构造"""
        raise NotImplementedError

    def seeds(self, points):
        """设种子"""
        raise NotImplementedError

    def run(self, image):
        """分割"""
        raise NotImplementedError
