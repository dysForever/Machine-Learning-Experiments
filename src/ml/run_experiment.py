"""Train and evaluate all eight models on the fixed digits split.

Run offline with one writer and restart the backend after successful output.
The legacy ml.run_c CLI also writes to result/models, so run its group checks
in a separate output directory via run_group_c if preserving this experiment.
"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ml.data import ROOT, load_data_split
from ml.evaluation import evaluate_model, predict_model, train_model
from ml.persistence import load_model, save_model
from ml.registry import MODEL_IDS


def run_experiment(result_dir=ROOT / "result"):
    """Generate a complete experiment, staging output until all models pass."""
    X_train, X_test, y_train, y_test, test_ids = load_data_split()
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "dataset": "digits",
        "train_count": len(y_train),
        "test_count": len(y_test),
        "random_state": 42,
        "preprocessing": "divide_by_16",
        "models": [],
    }
    rows = []
    with TemporaryDirectory(prefix=".experiment-", dir=result_dir) as directory:
        stage = Path(directory)
        for model_id in MODEL_IDS:
            model, fit_ms = train_model(model_id, X_train, y_train)
            before, _ = predict_model(model, X_test)
            path = stage / "models" / f"{model_id}.joblib"
            save_model(model, path)
            loaded = load_model(path)
            record, after = evaluate_model(loaded, X_test, y_test)
            if not np.array_equal(before, after):
                raise RuntimeError(f"{model_id} 保存加载前后的预测不一致")
            record.update(model_id=model_id, fit_ms=fit_ms)
            metrics["models"].append(record)
            rows.extend(
                (sample_id, model_id, int(actual), int(predicted))
                for sample_id, actual, predicted in zip(
                    test_ids, y_test, after, strict=True
                )
            )

        (stage / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        predictions_path = stage / "predictions.csv"
        with predictions_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "model_id", "y_true", "y_pred"])
            writer.writerows(rows)

        model_dir = result_dir / "models"
        model_dir.mkdir(exist_ok=True)
        metrics_path = result_dir / "metrics.json"
        # An interrupted publish must leave metrics unavailable until the next run.
        metrics_path.unlink(missing_ok=True)
        for model_id in MODEL_IDS:
            filename = f"{model_id}.joblib"
            (stage / "models" / filename).replace(model_dir / filename)
        predictions_path.replace(result_dir / "predictions.csv")
        (stage / "metrics.json").replace(metrics_path)

    for record in metrics["models"]:
        print(f"{record['model_id']}: accuracy={record['accuracy']:.4f}")
    print(f"结果目录: {result_dir}")


if __name__ == "__main__":
    run_experiment()
