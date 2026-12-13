"""Shared prediction/refit contract for the traditional GLM baselines.

Lasso calls https://github.com/scikit-learn/scikit-learn.
mRMR implements Peng, Long and Ding's mutual-information-difference criterion
(IEEE TPAMI 2005): https://home.penglab.com/proj/mRMR/.
Weight ranking and ridge refits are local routines. See THIRD_PARTY_NOTICES.txt.
"""
import numpy as np
from sklearn.linear_model import MultiTaskLasso, LogisticRegression
from sklearn.metrics import mutual_info_score
from aifs import AIFS, AIFSConfig, ContinuousConfig


class LinearPredictor:
    def __init__(self, coef, intercept, support, classes=None):
        self.coef_, self.intercept_, self.support_mask_ = coef, intercept, support
        self.classes_ = classes

    def predict(self, x):
        scores = np.asarray(x) @ self.coef_ + self.intercept_
        return self.classes_[scores.argmax(1)] if self.classes_ is not None else scores

    def get_support(self):
        return self.support_mask_.copy()


def full_fit(x, y, task, alpha, max_iter=None, numerical_backend="numpy"):
    from aifs import RuntimeConfig
    return AIFS(AIFSConfig(task=task, ridge_alpha=alpha, max_iter=0,
        continuous=ContinuousConfig(max_iter=max_iter),
        runtime=RuntimeConfig(numerical_backend=numerical_backend))).fit(x, y)


def refit(x, y, support, task, alpha):
    support = np.asarray(support, dtype=bool)
    d = x.shape[1]
    if support.any():
        fitted = full_fit(x[:, support], y, task, alpha, max_iter=512)
        coef = np.zeros((d, fitted.coef_.shape[1]))
        coef[support] = fitted.coef_
        return LinearPredictor(coef, fitted.intercept_, support, fitted.classes_)
    if task == "regression":
        yy = y[:, None] if y.ndim == 1 else y
        return LinearPredictor(np.zeros((d, yy.shape[1])), yy.mean(0), support)
    classes, counts = np.unique(y, return_counts=True)
    return LinearPredictor(np.zeros((d, len(classes))), np.log(counts/counts.sum()), support, classes)


def mrmr_ranking(x, y, k, bins=10):
    """Training-fold quantile discretization and mutual-information difference."""
    discrete = np.empty(x.shape, dtype=np.int16)
    for j in range(x.shape[1]):
        column = x[:, j]
        low, high = column.min(), column.max()
        if low == high:
            discrete[:, j] = 0
            continue
        edges = np.unique(np.quantile(column, np.linspace(0, 1, bins+1)[1:-1]))
        edges = edges[(edges > low) & (edges < high)]
        if not len(edges):
            unique = np.unique(column)
            edges = np.array([(unique[0]+unique[1])/2])
        discrete[:, j] = np.searchsorted(edges, column, side="right")
    relevance = np.array([mutual_info_score(discrete[:, j], y) for j in range(x.shape[1])])
    redundancy = np.zeros(x.shape[1])
    remaining, selected = np.ones(x.shape[1], bool), []
    for step in range(k):
        scores = relevance if step == 0 else relevance - redundancy/step
        chosen = int(np.argmax(np.where(remaining, scores, -np.inf)))
        selected.append(chosen)
        remaining[chosen] = False
        if step + 1 < k:
            for j in np.flatnonzero(remaining):
                redundancy[j] += mutual_info_score(discrete[:, chosen], discrete[:, j])
    return np.asarray(selected)


def fit_baseline(method, x, y, *, task, alpha=1e-5, penalty=0., k=10, seed=0,
                 coef_tol=1e-8, max_iter=10000, tolerance=1e-4):
    if method in {"top_weight", "mrmr"}:
        if not 1 <= k <= x.shape[1]:
            raise ValueError("k must fit the candidate feature count")
        if method == "top_weight":
            full = full_fit(x, y, task, alpha, max_iter=512)
            ranking = np.argsort(-np.square(full.coef_).sum(1), kind="stable")[:k]
        else:
            if task != "classification":
                raise ValueError("mRMR requires classification labels")
            ranking = mrmr_ranking(x, y, k)
        support = np.zeros(x.shape[1], bool)
        support[ranking] = True
        return refit(x, y, support, task, alpha)
    if method not in {"lasso", "lasso_refit"}:
        raise ValueError("Unknown baseline")
    if penalty == 0:
        return full_fit(x, y, task, alpha, max_iter=512)
    if penalty < 0:
        raise ValueError("penalty must be nonnegative")
    if task == "regression":
        yy = y[:, None] if y.ndim == 1 else y
        fitted = MultiTaskLasso(alpha=penalty, max_iter=max_iter, tol=tolerance,
                               selection="cyclic", random_state=seed).fit(x, yy)
        coef, classes = fitted.coef_.T, None
    else:
        from importlib.metadata import version
        major_minor = tuple(map(int, version("scikit-learn").split(".")[:2]))
        kwargs = dict(C=1/(len(x)*penalty), solver="saga", max_iter=max_iter,
                      tol=tolerance, random_state=seed)
        kwargs.update({"l1_ratio": 1.} if major_minor >= (1, 8) else {"penalty": "l1"})
        fitted = LogisticRegression(**kwargs).fit(x, y)
        coef, classes = fitted.coef_.T, fitted.classes_
        if len(classes) == 2:
            coef = np.column_stack((np.zeros(x.shape[1]), coef[:, 0]))
            fitted.intercept_ = np.r_[0., fitted.intercept_]
    support = (np.abs(coef) > coef_tol).any(1)
    if method == "lasso_refit":
        result = refit(x, y, support, task, alpha)
        result.selection_model_ = LinearPredictor(coef, fitted.intercept_, support, classes)
        return result
    return LinearPredictor(coef, fitted.intercept_, support, classes)
