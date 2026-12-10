import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from ml.data import load_data_split
from ml.evaluation import evaluate_model, predict_model, score_predictions, train_model
from ml.persistence import load_model, save_model
from ml.registry import create_model


class TestModelsD(unittest.TestCase):
    def test_c_models_are_available_through_the_public_factory(self):
        model = create_model("knn", {"n_neighbors": 2})
        self.assertEqual(model["classifier"].n_neighbors, 2)
        self.assertEqual(create_model("knn")["classifier"].n_neighbors, 3)
        self.assertEqual(create_model("svm", seed=7)["classifier"].random_state, 7)
        with self.assertRaisesRegex(ValueError, "unknown"):
            create_model("unknown")

    def test_recommended_parameters_and_fresh_instances(self):
        expected = {
            "decision_tree": {
                "criterion": "gini", "max_depth": 10, "min_samples_leaf": 1,
            },
            "random_forest": {
                "n_estimators": 200, "max_depth": None, "max_features": "sqrt",
            },
            "adaboost": {"n_estimators": 100, "learning_rate": 0.5},
            "mlp": {
                "hidden_layer_sizes": (64,), "activation": "relu", "solver": "adam",
                "alpha": 1e-3, "learning_rate_init": 1e-3, "max_iter": 500,
                "early_stopping": True, "validation_fraction": 0.15,
                "n_iter_no_change": 20,
            },
        }
        for model_id, params in expected.items():
            with self.subTest(model_id=model_id):
                default = create_model(model_id)
                other = create_model(model_id, seed=17)
                self.assertEqual(
                    list(default.named_steps), ["preprocess", "classifier"]
                )
                self.assertIsNot(default["preprocess"], other["preprocess"])
                self.assertIsNot(default["classifier"], other["classifier"])
                actual = default["classifier"].get_params(deep=False)
                self.assertEqual({key: actual[key] for key in params}, params)
                self.assertEqual(actual["random_state"], 42)
                self.assertEqual(other["classifier"].random_state, 17)

        default_tree = create_model("adaboost")["classifier"].estimator
        other_tree = create_model("adaboost", seed=17)["classifier"].estimator
        self.assertEqual(default_tree.get_params()["max_depth"], 2)
        self.assertEqual(default_tree.random_state, 42)
        self.assertEqual(other_tree.random_state, 17)
        self.assertIsNot(default_tree, other_tree)
        override = DecisionTreeClassifier(max_depth=3)
        params = {"estimator": override, "random_state": 19}
        classifier = create_model("adaboost", params, seed=17)["classifier"]
        self.assertIsNot(classifier.estimator, override)
        self.assertEqual(classifier.estimator.max_depth, 3)
        self.assertEqual(classifier.random_state, 19)

    def test_train_save_load_predict_on_real_digits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            X_train, X_test, y_train, y_test, _ = load_data_split(root / "split.json")
            for model_id in ("decision_tree", "random_forest", "adaboost", "mlp"):
                with self.subTest(model_id=model_id):
                    model, fit_ms = train_model(model_id, X_train, y_train)
                    before, _ = predict_model(model, X_test)
                    path = root / "models" / f"{model_id}.joblib"
                    save_model(model, path)
                    loaded = load_model(path)
                    metrics, after = evaluate_model(loaded, X_test, y_test)
                    self.assertEqual(after.shape, (360,))
                    self.assertTrue(np.issubdtype(after.dtype, np.integer))
                    np.testing.assert_array_equal(before, after)
                    single, elapsed = predict_model(loaded, X_test[:1])
                    np.testing.assert_array_equal(single, after[:1])
                    self.assertGreaterEqual(fit_ms, 0)
                    self.assertGreaterEqual(elapsed, 0)
                    with self.assertRaises(ValueError):
                        predict_model(loaded, [[0] * 63])
                    if model_id == "adaboost":
                        parameters = json.loads(json.dumps(metrics))["parameters"]
                        estimator = parameters["estimator"]
                        self.assertEqual(estimator["name"], "DecisionTreeClassifier")
                        self.assertEqual(estimator["parameters"]["max_depth"], 2)
                        self.assertEqual(estimator["parameters"]["random_state"], 42)

    def test_macro_metrics_include_missing_classes(self):
        metrics = score_predictions([0, 0, 1], [0, 2, 1])
        self.assertEqual(metrics["accuracy"], 2 / 3)
        self.assertAlmostEqual(metrics["precision_macro"], 2 / 10)
        self.assertAlmostEqual(metrics["recall_macro"], 1.5 / 10)
        self.assertAlmostEqual(metrics["f1_macro"], (2 / 3 + 1) / 10)
        self.assertEqual([entry["label"] for entry in metrics["per_class"]],
                         list(range(10)))
        self.assertEqual(metrics["per_class"][2]["support"], 0)
        self.assertEqual(metrics["confusion_matrix"][0][2], 1)
        self.assertEqual(metrics["confusion_matrix"][2][0], 0)
