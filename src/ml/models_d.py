"""Build fresh group D Pipelines using the shared digits preprocessor."""

from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from configs.models_d import ADABOOST_TREE_MAX_DEPTH, DEFAULTS
from ml.preprocess import make_preprocessor


CLASSIFIERS = {
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "adaboost": AdaBoostClassifier,
    "mlp": MLPClassifier,
}


def create_d_model(model_id, params=None, seed=42):
    options = {**DEFAULTS[model_id], "random_state": seed, **(params or {})}
    if model_id == "adaboost":
        if "estimator" not in options:
            options["estimator"] = DecisionTreeClassifier(
                max_depth=ADABOOST_TREE_MAX_DEPTH, random_state=seed
            )
        elif options["estimator"] is not None:
            options["estimator"] = clone(options["estimator"])
    classifier = CLASSIFIERS[model_id](**options)
    return Pipeline([("preprocess", make_preprocessor()), ("classifier", classifier)])
