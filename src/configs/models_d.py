"""Recommended starting parameters for the four group D classifiers."""

DEFAULTS = {
    "decision_tree": {
        "criterion": "gini",
        "max_depth": 10,
        "min_samples_leaf": 1,
    },
    "random_forest": {
        "n_estimators": 200,
        "max_depth": None,
        "max_features": "sqrt",
    },
    "adaboost": {
        "n_estimators": 100,
        "learning_rate": 0.5,
    },
    "mlp": {
        "hidden_layer_sizes": (64,),
        "activation": "relu",
        "solver": "adam",
        "alpha": 1e-3,
        "learning_rate_init": 1e-3,
        "max_iter": 500,
        "early_stopping": True,
        "validation_fraction": 0.15,
        "n_iter_no_change": 20,
    },
}

ADABOOST_TREE_MAX_DEPTH = 2
