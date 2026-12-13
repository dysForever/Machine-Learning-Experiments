"""启动时加载八个本地模型，并在内存中服务预测与样本请求。"""

import json
import logging
from pathlib import Path

from ml.data import ROOT, load_data_split
from ml.evaluation import predict_model
from ml.persistence import load_model
from ml.registry import MODEL_IDS, MODEL_NAMES

MODEL_DIR = ROOT / "result" / "models"
METRICS_PATH = ROOT / "result" / "metrics.json"

MISSING_MODEL = "模型 {model_id} 尚未加载"
LOGGER = logging.getLogger(__name__)


class ModelStore:
    """持有已加载的 Pipeline、测试样本和本地指标文件路径。"""

    def __init__(self, model_dir=MODEL_DIR, metrics_path=METRICS_PATH):
        self.model_dir = Path(model_dir)
        self.metrics_path = Path(metrics_path)
        self.models = {}
        self.load_errors = {}
        self._load_models()
        self.samples = self._load_samples()

    def _load_models(self):
        for model_id in MODEL_IDS:
            path = self.model_dir / f"{model_id}.joblib"
            try:
                model = load_model(path)
                # 预热一次，避免首个真实请求把首次调用的初始化开销算进 inference_ms。
                predict_model(model, [[0.0] * 64])
            except FileNotFoundError:
                self.load_errors[model_id] = f"缺少模型文件 {path}"
            except Exception as exc:  # 单个模型损坏不影响其余模型
                self.load_errors[model_id] = f"{type(exc).__name__}: {exc}"
            else:
                self.models[model_id] = model

    def _load_samples(self):
        try:
            _, x_test, _, y_test, test_ids = load_data_split()
        except (OSError, ValueError) as exc:
            LOGGER.warning("本地测试样本不可用: %s", exc)
            return None
        return [
            {
                "sample_id": sample_id,
                "values": [int(value) for value in pixels],
                "true_label": int(label),
            }
            for sample_id, pixels, label in zip(test_ids, x_test, y_test, strict=True)
        ]

    @property
    def model_infos(self):
        return [
            {
                "model_id": model_id,
                "display_name": MODEL_NAMES[model_id],
                "available": model_id in self.models,
            }
            for model_id in MODEL_IDS
        ]

    def is_available(self, model_id):
        return model_id in self.models

    def predict(self, model_id, values):
        """返回 (整数类别, 单样本推理耗时毫秒)；调用与对比共用同一函数。"""
        labels, elapsed_ms = predict_model(self.models[model_id], [values])
        return int(labels[0]), float(elapsed_ms)

    def compare(self, values):
        """依次运行八个模型，单个模型失败时保留该项并记录原因。"""
        results = []
        for model_id in MODEL_IDS:
            if not self.is_available(model_id):
                results.append(
                    {
                        "model_id": model_id,
                        "predicted_label": None,
                        "inference_ms": None,
                        "error": MISSING_MODEL.format(model_id=model_id),
                    }
                )
                continue
            try:
                label, elapsed_ms = self.predict(model_id, values)
            except Exception as exc:  # 记录后继续跑下一个模型
                results.append(
                    {
                        "model_id": model_id,
                        "predicted_label": None,
                        "inference_ms": None,
                        "error": str(exc) or type(exc).__name__,
                    }
                )
            else:
                results.append(
                    {
                        "model_id": model_id,
                        "predicted_label": label,
                        "inference_ms": elapsed_ms,
                        "error": None,
                    }
                )
        return results

    def read_metrics(self):
        with self.metrics_path.open(encoding="utf-8") as stream:
            metrics = json.load(stream)
        if not isinstance(metrics, dict):
            raise ValueError("指标文件必须包含 JSON 对象")
        return metrics
