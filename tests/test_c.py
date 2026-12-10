import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.datasets import load_digits

from ml.data import load_data_split
from ml.models_c import create_c_model
from ml.preprocess import divide_by_16
from ml.run_c import run_group_c


class TestGroupC(unittest.TestCase):
    def _write_formal_artifacts(self, result):
        model_ids = (
            "knn", "logistic_regression", "svm", "decision_tree",
            "random_forest", "adaboost", "gaussian_nb", "mlp",
        )
        artifacts = {
            result / "models" / f"{model_id}.joblib":
                f"existing formal {model_id} model\n".encode()
            for model_id in model_ids
        }
        artifacts[result / "metrics.json"] = b"existing formal metrics\n"
        artifacts[result / "predictions.csv"] = b"existing formal predictions\n"
        for path, content in artifacts.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        return artifacts

    def _assert_formal_artifacts_unchanged(self, artifacts):
        for path, content in artifacts.items():
            with self.subTest(formal_artifact=path.name):
                self.assertTrue(path.read_bytes() == content, f"正式产物被修改: {path}")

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
            formal_artifacts = self._write_formal_artifacts(result)
            split = load_data_split(result / "split.json")
            with patch("ml.run_c.load_data_split", return_value=split):
                run_group_c(result)
            self._assert_formal_artifacts_unchanged(formal_artifacts)
            _, X_test, _, y_test, ids = split
            metrics = json.loads((result / "group_c/metrics.json").read_text())
            with (result / "group_c/predictions.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1440)
            self.assertEqual({r["model_id"] for r in rows}, expected_ids)
            self.assertEqual({m["model_id"] for m in metrics["models"]}, expected_ids)
            for entry in metrics["models"]:
                model_id = entry["model_id"]
                with self.subTest(model_id=model_id):
                    model = joblib.load(result / "group_c/models" / f"{model_id}.joblib")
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

    def test_cli_preserves_formal_artifacts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = root / "result"
            formal_artifacts = self._write_formal_artifacts(result)
            source = Path(__file__).resolve().parents[1] / "src"
            environment = os.environ.copy()
            environment["PYTHONPATH"] = str(source)
            script = """
from pathlib import Path
import runpy
import sys

import ml.data as data

root = Path(sys.argv[1])
load_data_split = data.load_data_split
data.ROOT = root
data.load_data_split = lambda: load_data_split(root / "data/split_manifest.json")
runpy.run_module("ml.run_c", run_name="__main__")
"""
            completed = subprocess.run(
                [sys.executable, "-B", "-c", script, str(root)],
                cwd=root, env=environment, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self._assert_formal_artifacts_unchanged(formal_artifacts)
            output = result / "group_c"
            expected_ids = {"knn", "logistic_regression", "svm", "gaussian_nb"}
            self.assertEqual({path.stem for path in (output / "models").glob("*.joblib")},
                             expected_ids)
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual({entry["model_id"] for entry in metrics["models"]}, expected_ids)
            with (output / "predictions.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1440)
            self.assertEqual({row["model_id"] for row in rows}, expected_ids)
            self.assertTrue((root / "data/split_manifest.json").is_file())
