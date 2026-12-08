"""The model IDs, display order, and Pipeline factory shared by C, D and A."""

from ml.models_c import CLASSIFIERS as C_CLASSIFIERS, create_c_model
from ml.models_d import create_d_model


MODEL_NAMES = {
    "knn": "k 近邻",
    "logistic_regression": "多分类逻辑回归",
    "svm": "RBF 核 SVM",
    "decision_tree": "CART 决策树",
    "random_forest": "随机森林",
    "adaboost": "AdaBoost",
    "gaussian_nb": "高斯朴素贝叶斯",
    "mlp": "多层感知机",
}
MODEL_IDS = tuple(MODEL_NAMES)


def create_model(model_id, params=None, seed=42):
    """Build a new Pipeline, with optional classifier parameter overrides."""
    if model_id not in MODEL_NAMES:
        raise ValueError(f"未知模型编号: {model_id}")
    if model_id in C_CLASSIFIERS:
        return create_c_model(model_id, params, seed)
    return create_d_model(model_id, params, seed)
