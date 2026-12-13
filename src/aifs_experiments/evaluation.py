"""Test-independent nearest-budget selection and task-appropriate metrics."""
import numpy as np
from sklearn.metrics import r2_score, f1_score, mean_squared_error


def metrics(y, prediction, task, *, classes=None, external=False):
    y, prediction = np.asarray(y), np.asarray(prediction)
    if task == "classification":
        known = np.isin(y, classes) if classes is not None else np.ones(len(y), bool)
        if not known.any():
            raise ValueError("No test cells have labels represented in training")
        labels = np.unique(y[known])
        return dict(macro_f1=float(f1_score(y[known], prediction[known], labels=labels,
            average="macro", zero_division=0)), evaluated_cells=int(known.sum()),
            excluded_cells=int((~known).sum()))
    y = y[:, None] if y.ndim == 1 else y
    prediction = prediction[:, None] if prediction.ndim == 1 else prediction
    result = dict(mse=float(mean_squared_error(y, prediction)), r2=float(r2_score(y, prediction)))
    if external:
        a, b = y-y.mean(0), prediction-prediction.mean(0)
        denom = np.sqrt((a*a).sum(0)*(b*b).sum(0))
        valid = denom > 0
        result["pearsonr"] = float(np.mean((a*b).sum(0)[valid]/denom[valid])) if valid.any() else None
        result["pearson_valid_targets"] = int(valid.sum())
    return result


def nearest(rows, target):
    available = [r for r in rows if r["k"] > 0]
    if not available:
        raise ValueError("No positive-support candidate for nearest-k comparison")
    return min(available, key=lambda r: (abs(r["k"]-target),
        -r.get("selection_train_score", r["train_score"]), r["penalty"]))


def summarize(rows, targets):
    from collections import defaultdict
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"], row["method"], row["fold"]].append(row)
    result = []
    for (task, method, fold), group in sorted(groups.items()):
        for target in targets:
            chosen = nearest(group, target)
            result.append(dict(chosen, target_k=target,
                matched=abs(chosen["k"]-target)<=max(2, target/4)))
    return result
