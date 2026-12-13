"""Full-feature initialization fitted on the training data."""
import warnings
import numpy as np


def fit_full_feature_head(x, y, config):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression, Ridge

    config.validate()
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all() or len(y) != len(x):
        raise ValueError("Invalid full-feature training data")
    classes = None
    if config.task == "classification":
        classes = np.unique(y)
        if y.ndim != 1 or len(classes) < 2:
            raise ValueError("Classification requires at least two classes")
        c = (2.0 if len(classes) == 2 else 1.0) / config.ridge_alpha if config.ridge_alpha else np.inf
        estimator = LogisticRegression(C=c, solver="lbfgs", fit_intercept=True,
                                       max_iter=config.full_fit_max_iter, tol=config.full_fit_tol)
        solver = "sklearn.LogisticRegression(lbfgs)"
    else:
        if y.ndim not in (1, 2) or not np.isfinite(y).all():
            raise ValueError("Invalid regression targets")
        estimator = Ridge(alpha=config.ridge_alpha, fit_intercept=True, solver="svd")
        solver = "sklearn.Ridge(svd)"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(x, y)
    for w in caught:
        warnings.warn(str(w.message), w.category, stacklevel=2)
    coef = np.atleast_2d(estimator.coef_).copy()
    intercept = np.atleast_1d(estimator.intercept_).copy()
    if config.task == "classification" and len(classes) == 2:
        coef = np.concatenate((-coef / 2, coef / 2), axis=0)
        intercept = np.concatenate((-intercept / 2, intercept / 2))
    if not np.isfinite(coef).all() or not np.isfinite(intercept).all():
        raise FloatingPointError("Non-finite full-feature head")
    return dict(coef=coef, intercept=intercept, classes=classes, metadata=dict(
        method="full_fit", solver=solver, ridge_alpha=config.ridge_alpha,
        max_iter=config.full_fit_max_iter, tol=config.full_fit_tol,
        n_iter=np.asarray(getattr(estimator, "n_iter_", [])).tolist(),
        converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught),
        warnings=[str(w.message) for w in caught],
        n_train=len(x), n_features=x.shape[1]))
