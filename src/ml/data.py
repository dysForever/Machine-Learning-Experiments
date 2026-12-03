"""公共 digits 数据入口。原始行号是样本在各模块中的稳定标识。"""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "split_manifest.json"


def load_data_split(manifest_path=MANIFEST):
    """返回原始像素、整数标签和与测试数据对齐的升序样本编号。"""
    X, y = load_digits(return_X_y=True)
    train, test = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=42
    )
    test.sort()
    expected = {
        "dataset": "digits", "random_state": 42,
        "train_indices": train.tolist(), "test_indices": test.tolist(),
    }
    path = Path(manifest_path)
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            saved = json.load(stream)
        if saved != expected:
            raise ValueError(f"已有划分与项目固定划分不一致，请核对 {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
            json.dump(expected, stream)
            stream.write("\n")
        Path(stream.name).replace(path)
    test_ids = [f"digits:{index}" for index in test]
    return X[train], X[test], y[train], y[test], test_ids
