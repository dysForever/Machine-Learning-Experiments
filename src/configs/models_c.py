"""第一组模型的实验配置。"""

DEFAULTS = {
    "knn": {"n_neighbors": 3, "weights": "distance", "p": 2},
    "logistic_regression": {"solver": "lbfgs", "C": 1, "max_iter": 2000},
    "svm": {"kernel": "rbf", "C": 10, "gamma": "scale"},
    "gaussian_nb": {"var_smoothing": 1e-3},
}
