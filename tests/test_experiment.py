import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ml.data import load_data_split
from ml.persistence import load_model
from ml.run_experiment import run_experiment


EXPECTED_IDS = (
    "knn", "logistic_regression", "svm", "decision_tree",
    "random_forest", "adaboost", "gaussian_nb", "mlp",
)


class TestExperiment(unittest.TestCase):
    def test_eight_models_and_results_agree_with_real_digits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run_experiment(root)
            result = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
            predictions_path = root / "predictions.csv"
            with predictions_path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames,
                                 ["sample_id", "model_id", "y_true", "y_pred"])
                rows = list(reader)

            _, X_test, _, y_test, ids = load_data_split(root / "split.json")
            metadata = {
                "dataset": "digits", "train_count": 1437, "test_count": 360,
                "random_state": 42, "preprocessing": "divide_by_16",
            }
            self.assertEqual(set(result), set(metadata) | {"models"})
            self.assertEqual({key: result[key] for key in metadata}, metadata)
            self.assertEqual(tuple(item["model_id"] for item in result["models"]),
                             EXPECTED_IDS)
            self.assertEqual({file.name for file in (root / "models").iterdir()},
                             {f"{model_id}.joblib" for model_id in EXPECTED_IDS})
            self.assertEqual(len(rows), 2880)
            self.assertEqual(len({(row["sample_id"], row["model_id"]) for row in rows}),
                             2880)

            for record in result["models"]:
                model_id = record["model_id"]
                with self.subTest(model_id=model_id):
                    selected = [row for row in rows if row["model_id"] == model_id]
                    self.assertEqual([row["sample_id"] for row in selected], ids)
                    np.testing.assert_array_equal(
                        [int(row["y_true"]) for row in selected], y_test
                    )
                    predicted = np.array([int(row["y_pred"]) for row in selected])
                    self.assertTrue(((predicted >= 0) & (predicted <= 9)).all())
                    model = load_model(root / "models" / f"{model_id}.joblib")
                    np.testing.assert_array_equal(model.predict(X_test), predicted)
                    np.testing.assert_array_equal(
                        model["preprocess"].transform(X_test), X_test / 16
                    )
                    self.check_metrics(record, y_test, predicted)

    def check_metrics(self, record, y_true, y_pred):
        self.assertEqual(set(record), {
            "model_id", "parameters", "accuracy", "precision_macro", "recall_macro",
            "f1_macro", "per_class", "confusion_matrix", "fit_ms", "inference_mean_ms",
        })
        self.assertIsInstance(record["parameters"], dict)
        for key in ("fit_ms", "inference_mean_ms"):
            self.assertTrue(math.isfinite(record[key]))
            self.assertGreaterEqual(record[key], 0)

        counts = np.zeros((10, 10), dtype=int)
        np.add.at(counts, (y_true, y_pred), 1)
        np.testing.assert_array_equal(record["confusion_matrix"], counts)
        self.assertEqual(counts.sum(), 360)
        self.assertAlmostEqual(record["accuracy"], np.trace(counts) / counts.sum())
        self.assertEqual(len(record["per_class"]), 10)
        for label, entry in enumerate(record["per_class"]):
            self.assertEqual(
                set(entry), {"label", "precision", "recall", "f1", "support"}
            )
            true_positives = counts[label, label]
            support = counts[label, :].sum()
            predicted_count = counts[:, label].sum()
            self.assertEqual(entry["label"], label)
            self.assertEqual(entry["support"], support)
            precision = true_positives / predicted_count if predicted_count else 0
            recall = true_positives / support if support else 0
            self.assertAlmostEqual(entry["precision"], precision)
            self.assertAlmostEqual(entry["recall"], recall)
            self.assertAlmostEqual(
                entry["f1"], 2 * true_positives / (support + predicted_count)
            )
        for key, section in (("precision_macro", "precision"),
                             ("recall_macro", "recall"), ("f1_macro", "f1")):
            mean = sum(item[section] for item in record["per_class"]) / 10
            self.assertAlmostEqual(record[key], mean)

    def test_training_failure_preserves_previous_results(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / "metrics.json", root / "predictions.csv",
                     root / "models" / "knn.joblib"]
            paths[-1].parent.mkdir()
            for path in paths:
                path.write_bytes(b"previous")
            with patch(
                "ml.run_experiment.train_model", side_effect=RuntimeError("fit failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "fit failed"):
                    run_experiment(root)
            self.assertTrue(all(path.read_bytes() == b"previous" for path in paths))
