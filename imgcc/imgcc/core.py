"""imgcc 核心 API（初始未实现，仅标准库）。"""


class ConnectedComp:
    def __init__(self, mode):
        """构造"""
        raise NotImplementedError

    def label(self, image):
        """标记"""
        raise NotImplementedError

    def count(self, image):
        """分量数"""
        raise NotImplementedError
