"""Shared training, timed prediction, and evaluation on raw digits pixels."""

from time import perf_counter

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from ml.registry import create_model


LABELS = tuple(range(10))


def train_model(model_id, X_train, y_train, params=None, seed=42):
    """Build and fit a Pipeline, returning the model and elapsed fit milliseconds."""
    model = create_model(model_id, params, seed)
    start = perf_counter()
    model.fit(X_train, y_train)
    return model, (perf_counter() - start) * 1000


def predict_model(model, X_raw):
    """Return integer labels and total predict milliseconds for the input batch."""
    start = perf_counter()
    labels = model.predict(X_raw)
    elapsed_ms = (perf_counter() - start) * 1000
    labels = np.asarray(labels)
    if labels.shape != (len(X_raw),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("模型应为每个样本返回一个整数类别")
    if ((labels < LABELS[0]) | (labels > LABELS[-1])).any():
        raise ValueError("模型类别必须在 0 到 9 之间")
    return labels, elapsed_ms


def score_predictions(y_true, y_pred):
    """Score all ten labels, with zero for undefined precision, recall or F1."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "per_class": [
            {
                "label": label,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(LABELS)
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def _classifier_parameters(classifier):
    params = classifier.get_params(deep=False)
    for name, value in params.items():
        if isinstance(value, BaseEstimator):
            params[name] = {
                "name": type(value).__name__,
                "parameters": _classifier_parameters(value),
            }
        elif isinstance(value, np.generic):
            params[name] = value.item()
    return params


def evaluate_model(model, X_test, y_test):
    """Evaluate a reloaded Pipeline in one batch and return metrics and labels."""
    predicted, total_ms = predict_model(model, X_test)
    metrics = score_predictions(y_test, predicted)
    metrics["parameters"] = _classifier_parameters(model["classifier"])
    metrics["inference_mean_ms"] = total_ms / len(y_test)
    return metrics, predicted
