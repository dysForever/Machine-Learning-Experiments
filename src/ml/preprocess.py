"""所有模型都可以复用的原始像素校验和预处理。"""

from numbers import Real

import numpy as np
from sklearn.preprocessing import FunctionTransformer


def divide_by_16(values):
    # 保留列表元素类型，以识别夹在数字之间的 True / False。
    pixels = values if isinstance(values, np.ndarray) else np.asarray(values, dtype=object)
    if pixels.ndim != 2 or pixels.shape[1] != 64 or pixels.shape[0] == 0:
        raise ValueError("输入应为非空的 (N, 64) 原始像素矩阵")
    if pixels.dtype.kind == "O":
        for value in pixels.flat:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError("像素必须是数值")
            if not 0 <= value <= 16:
                raise ValueError("像素必须是 [0, 16] 内的有限数值")
    elif pixels.dtype.kind not in "iuf":
        raise ValueError("像素必须是数值")
    elif not np.isfinite(pixels).all() or (pixels < 0).any() or (pixels > 16).any():
        raise ValueError("像素必须是 [0, 16] 内的有限数值")
    return pixels.astype(np.float64, copy=False) / 16.0


def make_preprocessor():
    return FunctionTransformer(divide_by_16, validate=False)
