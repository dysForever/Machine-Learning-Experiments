import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
from sklearn.datasets import load_digits

from ml.data import load_data_split
from ml.models_c import create_c_model
from ml.preprocess import divide_by_16
from ml.run_c import run_group_c


class TestGroupC(unittest.TestCase):
    def test_split_and_ids(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.json"
            train, test, y_train, y_test, ids = load_data_split(path)
            self.assertEqual((len(train), len(test)), (1437, 360))
            manifest = json.loads(path.read_text())
            indices = manifest["test_indices"]
            self.assertEqual(ids, [f"digits:{i}" for i in sorted(indices)])
            self.assertEqual(len(set(indices) | set(manifest["train_indices"])), 1797)
            raw, y = load_digits(return_X_y=True)
            np.testing.assert_array_equal(raw[indices], test)
            np.testing.assert_array_equal(y[indices], y_test)
            np.testing.assert_array_equal(y[manifest["train_indices"]], y_train)
            self.assertEqual(load_data_split(path)[-1], ids)

    def test_scaling_and_validation(self):
        sample = [[0, 8, 16] + [0] * 61]
        np.testing.assert_array_equal(divide_by_16(sample)[0, :3], [0, 0.5, 1])
        for bad in (True, "8", float("nan"), float("inf"), -1, 17, 10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                divide_by_16([[bad] + [0] * 63])
        with self.assertRaises(ValueError):
            divide_by_16([[2] * 63])

    def test_fresh_model_instances(self):
        a = create_c_model("knn", {"n_neighbors": 1})
        b = create_c_model("knn")
        self.assertEqual(a["classifier"].n_neighbors, 1)
        self.assertEqual(b["classifier"].n_neighbors, 3)
        self.assertIsNot(a["preprocess"], b["preprocess"])

    def test_evaluation_and_saved_models(self):
        expected_ids = {"knn", "logistic_regression", "svm", "gaussian_nb"}
        with TemporaryDirectory() as tmp:
            result = Path(tmp)
            run_group_c(result)
            _, X_test, _, y_test, ids = load_data_split()
            metrics = json.loads((result / "group_c/metrics.json").read_text())
            with (result / "group_c/predictions.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1440)
            self.assertEqual({r["model_id"] for r in rows}, expected_ids)
            self.assertEqual({m["model_id"] for m in metrics["models"]}, expected_ids)
            for entry in metrics["models"]:
                model_id = entry["model_id"]
                with self.subTest(model_id=model_id):
                    model = joblib.load(result / "models" / f"{model_id}.joblib")
                    selected = [r for r in rows if r["model_id"] == model_id]
                    self.assertEqual([r["sample_id"] for r in selected], ids)
                    predicted = np.array([int(r["y_pred"]) for r in selected])
                    np.testing.assert_array_equal([int(r["y_true"]) for r in selected], y_test)
                    np.testing.assert_array_equal(model.predict(X_test), predicted)
                    transformed = model["preprocess"].transform(X_test)
                    np.testing.assert_array_equal(transformed, X_test / 16)
                    counts = np.zeros((10, 10), dtype=int)
                    np.add.at(counts, (y_test, predicted), 1)
                    np.testing.assert_array_equal(counts, entry["confusion_matrix"])
                    self.assertEqual(counts.sum(), 360)
                    self.assertAlmostEqual(np.trace(counts) / 360, entry["accuracy"])
                    denominators = counts.sum(axis=0) + counts.sum(axis=1)
                    self.assertAlmostEqual((2 * counts.diagonal() / denominators).mean(),
                                           entry["f1_macro"])
