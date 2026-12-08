"""Save and load fitted scikit-learn Pipelines using joblib."""

from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline


def save_model(model, path):
    """Save the full Pipeline and create its parent directory if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path):
    """Load a Pipeline from a trusted local experiment file."""
    model = joblib.load(path)
    if not isinstance(model, Pipeline):
        raise ValueError(f"文件未包含 scikit-learn Pipeline: {path}")
    return model
