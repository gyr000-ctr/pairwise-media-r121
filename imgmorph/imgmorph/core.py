"""imgmorph 核心 API（初始未实现，仅标准库）。"""


class Morph:
    def __init__(self, w, h):
        """构造"""
        raise NotImplementedError

    def dilate(self, image):
        """膨胀"""
        raise NotImplementedError

    def distance(self, image):
        """距离变换"""
        raise NotImplementedError
