"""运行 C 组四模型自测，全部产物保存到 result/group_c/。

正式八模型及汇总结果由 ml.run_experiment 生成到 result/。
"""

import csv
import json
from pathlib import Path

import numpy as np

from ml.data import ROOT, load_data_split
from ml.evaluation import evaluate_model, predict_model, train_model
from ml.evaluation import score_predictions as score_predictions
from ml.models_c import CLASSIFIERS
from ml.persistence import load_model, save_model


def run_group_c(result_dir):
    """在给定结果根目录的 group_c/ 下生成四模型和局部评估文件。"""
    X_train, X_test, y_train, y_test, ids = load_data_split()
    output = Path(result_dir) / "group_c"
    model_dir = output / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    metrics = {
        "dataset": "digits", "train_count": len(y_train), "test_count": len(y_test),
        "random_state": 42, "preprocessing": "divide_by_16", "models": [],
    }
    rows = []
    for model_id in CLASSIFIERS:
        model, fit_ms = train_model(model_id, X_train, y_train)
        before, _ = predict_model(model, X_test)
        path = model_dir / f"{model_id}.joblib"
        save_model(model, path)
        loaded = load_model(path)
        record, predicted = evaluate_model(loaded, X_test, y_test)
        np.testing.assert_array_equal(predicted, before)
        record.update(model_id=model_id, fit_ms=fit_ms)
        metrics["models"].append(record)
        rows.extend(zip(ids, [model_id] * len(ids), y_test, predicted, strict=True))
        print(f"{model_id}: {int(np.sum(predicted == y_test))}/{len(ids)} 正确")
    (output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "model_id", "y_true", "y_pred"])
        writer.writerows(rows)


if __name__ == "__main__":
    run_group_c(ROOT / "result")
