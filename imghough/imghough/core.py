"""imghough 核心 API（初始未实现，仅标准库）。"""


class Hough:
    def __init__(self, res, peaks):
        """构造"""
        raise NotImplementedError

    def accumulate(self, image):
        """累加"""
        raise NotImplementedError

    def lines(self, image):
        """检线"""
        raise NotImplementedError
