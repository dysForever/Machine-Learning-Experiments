"""后端接口检查：模型来自临时目录，不依赖本地训练产物。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from backend.main import create_app
from backend.store import ModelStore
from ml.data import load_data_split
from ml.persistence import save_model
from ml.preprocess import make_preprocessor
from ml.registry import MODEL_IDS, MODEL_NAMES

METRICS = {
    "dataset": "digits",
    "train_count": 1437,
    "test_count": 360,
    "random_state": 42,
    "preprocessing": "divide_by_16",
    "models": [
        {
            "model_id": model_id,
            "parameters": {},
            "accuracy": 0.9,
            "precision_macro": 0.9,
            "recall_macro": 0.9,
            "f1_macro": 0.9,
            "per_class": [],
            "confusion_matrix": [[0] * 10 for _ in range(10)],
            "fit_ms": 1.0,
            "inference_mean_ms": 0.1,
        }
        for model_id in MODEL_IDS
    ],
}


def build_store(root, model_ids=MODEL_IDS, with_metrics=True):
    model_dir = Path(root) / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    # 接口检查只关心流程，用一个廉价 Pipeline 代表八个模型。
    pixels, labels = load_digits(return_X_y=True)
    pipeline = Pipeline(
        [("preprocess", make_preprocessor()), ("classifier", KNeighborsClassifier(1))]
    ).fit(pixels[:300], labels[:300])
    for model_id in model_ids:
        save_model(pipeline, model_dir / f"{model_id}.joblib")
    metrics_path = Path(root) / "metrics.json"
    if with_metrics:
        metrics_path.write_text(json.dumps(METRICS), encoding="utf-8")
    return ModelStore(model_dir=model_dir, metrics_path=metrics_path)


class ApiTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = TemporaryDirectory()
        cls.store = build_store(cls._tmp.name)
        with TestClient(create_app(cls.store)) as client:
            cls.sample = client.get("/api/v1/samples").json()["samples"][0]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def client(self):
        return TestClient(create_app(self.store))

    def test_models_fixed_order_and_names(self):
        with self.client() as client:
            payload = client.get("/api/v1/models").json()
        self.assertEqual(
            [item["model_id"] for item in payload["models"]], list(MODEL_IDS)
        )
        self.assertEqual(
            [item["display_name"] for item in payload["models"]],
            [MODEL_NAMES[model_id] for model_id in MODEL_IDS],
        )
        self.assertTrue(all(item["available"] for item in payload["models"]))

    def test_samples_shape_and_order(self):
        with self.client() as client:
            payload = client.get("/api/v1/samples").json()
        samples = payload["samples"]
        self.assertEqual(len(samples), 360)
        ids = [sample["sample_id"] for sample in samples]
        self.assertEqual(ids, sorted(ids, key=lambda text: int(text.split(":")[1])))
        for sample in samples:
            self.assertEqual(len(sample["values"]), 64)
            self.assertIsInstance(sample["true_label"], int)
            self.assertIn(sample["true_label"], range(10))
            self.assertTrue(all(0 <= value <= 16 for value in sample["values"]))

    def test_predict_returns_label_and_time(self):
        with self.client() as client:
            response = client.post(
                "/api/v1/predict",
                json={"model_id": "knn", "values": self.sample["values"]},
            )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["model_id"], "knn")
        self.assertIn(payload["predicted_label"], range(10))
        self.assertGreaterEqual(payload["inference_ms"], 0)

    def test_predict_rejects_invalid_input(self):
        values = self.sample["values"]
        cases = {
            "短数组": values[:63],
            "长数组": values + [0],
            "负数": [-1] + values[1:],
            "超范围": [17] + values[1:],
            "布尔值": [True] + values[1:],
            "数字字符串": ["8"] + values[1:],
            "空值": None,
            "非数值": ["x"] + values[1:],
        }
        with self.client() as client:
            for name, bad in cases.items():
                with self.subTest(name):
                    body = {"model_id": "knn", "values": bad}
                    self.assertEqual(
                        client.post("/api/v1/predict", json=body).status_code, 422
                    )
            with self.subTest("缺少 values"):
                body = {"model_id": "knn"}
                self.assertEqual(
                    client.post("/api/v1/predict", json=body).status_code, 422
                )
            with self.subTest("多余字段"):
                body = {"model_id": "knn", "values": values, "extra": 1}
                self.assertEqual(
                    client.post("/api/v1/predict", json=body).status_code, 422
                )
            with self.subTest("未登记模型"):
                body = {"model_id": "unknown", "values": values}
                self.assertEqual(
                    client.post("/api/v1/predict", json=body).status_code, 404
                )

    def test_both_prediction_endpoints_reject_non_finite_pixels(self):
        with self.client() as client:
            for token in ("NaN", "Infinity", "-Infinity", "1e400"):
                pixels = ",".join([token] + ["0"] * 63)
                for endpoint, model in (
                    ("predict", '"model_id":"knn",'), ("compare", "")
                ):
                    with self.subTest(endpoint=endpoint, token=token):
                        response = client.post(
                            f"/api/v1/{endpoint}",
                            content=f'{{{model}"values":[{pixels}]}}',
                            headers={"Content-Type": "application/json"},
                        )
                        self.assertEqual(response.status_code, 422)
                        errors = response.json()["detail"]
                        self.assertTrue(
                            any("values" in error["loc"] for error in errors)
                        )

    def test_compare_runs_all_models(self):
        with self.client() as client:
            response = client.post(
                "/api/v1/compare", json={"values": self.sample["values"]}
            )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        ids = [item["model_id"] for item in payload["results"]]
        self.assertEqual(ids, list(MODEL_IDS))
        for item in payload["results"]:
            self.assertIn(item["predicted_label"], range(10))
            self.assertGreaterEqual(item["inference_ms"], 0)
            self.assertIsNone(item["error"])
        self.assertIn(payload["agree"], (True, False))

    def test_metrics_passthrough(self):
        with self.client() as client:
            response = client.get("/api/v1/metrics")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), METRICS)


class MissingModelTestCase(unittest.TestCase):
    def test_missing_model_is_reported_not_fatal(self):
        with TemporaryDirectory() as tmp:
            kept = [mid for mid in MODEL_IDS if mid != "svm"]
            store = build_store(tmp, model_ids=kept)
            with TestClient(create_app(store)) as client:
                models = client.get("/api/v1/models").json()["models"]
                missing = [item for item in models if not item["available"]]
                self.assertEqual([item["model_id"] for item in missing], ["svm"])

                values = client.get("/api/v1/samples").json()["samples"][0]["values"]
                predict = client.post(
                    "/api/v1/predict", json={"model_id": "svm", "values": values}
                )
                self.assertEqual(predict.status_code, 503)

                compare = client.post("/api/v1/compare", json={"values": values})
                self.assertEqual(compare.status_code, 200)
                payload = compare.json()
                failed = [item for item in payload["results"] if item["error"]]
                self.assertEqual([item["model_id"] for item in failed], ["svm"])
                self.assertIsNone(payload["agree"])

    def test_compare_all_failed_returns_503(self):
        with TemporaryDirectory() as tmp:
            store = build_store(tmp, model_ids=())
            with TestClient(create_app(store)) as client:
                values = client.get("/api/v1/samples").json()["samples"][0]["values"]
                response = client.post("/api/v1/compare", json={"values": values})
        self.assertEqual(response.status_code, 503)
        payload = response.json()
        self.assertEqual(len(payload["results"]), 8)
        labels = [item["predicted_label"] for item in payload["results"]]
        self.assertTrue(all(label is None for label in labels))
        self.assertIsNone(payload["agree"])

    def test_metrics_missing_returns_503(self):
        with TemporaryDirectory() as tmp:
            store = build_store(tmp, with_metrics=False)
            with TestClient(create_app(store)) as client:
                response = client.get("/api/v1/metrics")
        self.assertEqual(response.status_code, 503)

    def test_invalid_split_returns_503_without_disabling_models(self):
        with TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "split_manifest.json"
            manifest.write_text('{"dataset":"digits"}', encoding="utf-8")
            with patch(
                "backend.store.load_data_split",
                side_effect=lambda: load_data_split(manifest),
            ):
                store = build_store(tmp, model_ids=("knn",))
            with TestClient(create_app(store)) as client:
                response = client.get("/api/v1/samples")
                self.assertEqual(response.status_code, 503)
                self.assertIn("测试样本", response.json()["detail"])
                prediction = client.post(
                    "/api/v1/predict", json={"model_id": "knn", "values": [0] * 64}
                )
                self.assertEqual(prediction.status_code, 200)

    def test_invalid_metrics_files_return_503_with_detail(self):
        with TemporaryDirectory() as tmp:
            store = build_store(tmp, model_ids=(), with_metrics=False)
            with TestClient(create_app(store)) as client:
                for content in (b"{", b"\xff\x00", b"[]", b'{"accuracy":NaN}'):
                    with self.subTest(content=content):
                        store.metrics_path.write_bytes(content)
                        response = client.get("/api/v1/metrics")
                        self.assertEqual(response.status_code, 503)
                        self.assertIn("指标文件", response.json()["detail"])
                store.metrics_path.unlink()
                store.metrics_path.mkdir()
                response = client.get("/api/v1/metrics")
                self.assertEqual(response.status_code, 503)
                self.assertIn("指标文件", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
