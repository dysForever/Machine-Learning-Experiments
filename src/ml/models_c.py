"""供公共模型工厂调用的第一组四种模型，每次创建独立 Pipeline。"""

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from configs.models_c import DEFAULTS
from ml.preprocess import make_preprocessor

CLASSIFIERS = {
    "knn": KNeighborsClassifier,
    "logistic_regression": LogisticRegression,
    "svm": SVC,
    "gaussian_nb": GaussianNB,
}


def create_c_model(model_id, params=None, seed=42):
    options = DEFAULTS[model_id].copy()
    if model_id in {"logistic_regression", "svm"}:
        options["random_state"] = seed
    options.update(params or {})
    classifier = CLASSIFIERS[model_id](**options)
    return Pipeline([("preprocess", make_preprocessor()), ("classifier", classifier)])
