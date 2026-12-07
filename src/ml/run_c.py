"""运行第一组四模型独立自测，生成供 D 汇总的局部结果。"""

import csv
import json
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from ml.data import ROOT, load_data_split
from ml.models_c import CLASSIFIERS, create_c_model


def score_predictions(y_true, y_pred):
    labels = list(range(10))
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p.mean()), "recall_macro": float(r.mean()),
        "f1_macro": float(f.mean()),
        "per_class": [
            {"label": i, "precision": float(p[i]), "recall": float(r[i]),
             "f1": float(f[i]), "support": int(support[i])}
            for i in labels
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def run_group_c(result_dir):
    X_train, X_test, y_train, y_test, ids = load_data_split()
    model_dir = result_dir / "models"
    output = result_dir / "group_c"
    model_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    metrics = {
        "dataset": "digits", "train_count": len(y_train), "test_count": len(y_test),
        "random_state": 42, "preprocessing": "divide_by_16", "models": [],
    }
    rows = []
    for model_id in CLASSIFIERS:
        model = create_c_model(model_id)
        start = perf_counter()
        model.fit(X_train, y_train)
        fit_ms = (perf_counter() - start) * 1000
        before = model.predict(X_test)
        path = model_dir / f"{model_id}.joblib"
        joblib.dump(model, path)
        loaded = joblib.load(path)
        start = perf_counter()
        predicted = loaded.predict(X_test)
        mean_ms = (perf_counter() - start) * 1000 / len(y_test)
        np.testing.assert_array_equal(predicted, before)
        record = score_predictions(y_test, predicted)
        record.update(model_id=model_id, parameters=model["classifier"].get_params(),
                      fit_ms=fit_ms, inference_mean_ms=mean_ms)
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
