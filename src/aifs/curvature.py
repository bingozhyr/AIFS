"""Exact support derivatives and diagonal/first-order ablations."""


def gradient_curvature(x, y, w, b, s, task, mode, ops, gram=None, chunk_rows=None):
    n, d = x.shape
    prediction = x @ (w * s[:, None]) + b
    if task == "regression":
        gradient = ops.sum(w * (x.T @ (prediction - y) / n), axis=1)
        if mode == "first_order":
            return gradient, ops.zeros((d, d))
        if mode == "diagonal":
            diagonal = ops.sum(x * x, axis=0) / n * ops.sum(w * w, axis=1)
            return gradient, ops.diag(diagonal)
        return gradient, gram * (w @ w.T)

    probabilities = ops.softmax(prediction)
    residual = ops.copy(probabilities)
    residual[ops.arange(n), y] -= 1.0
    gradient = ops.sum(w * (x.T @ residual), axis=1) / n
    if mode == "first_order":
        return gradient, ops.zeros((d, d))
    # Row chunks bound temporary GPU memory without changing the analytic formula.
    h = ops.zeros((d,)) if mode == "diagonal" else ops.zeros((d, d))
    rows = chunk_rows or n
    for start in range(0, n, rows):
        xb, pb = x[start : start + rows], probabilities[start : start + rows]
        projected = xb * (pb @ w.T)
        if mode == "diagonal":
            h += ops.sum((xb * xb) * (pb @ (w * w).T), axis=0)
            h -= ops.sum(projected * projected, axis=0)
        else:
            for c in range(w.shape[1]):
                weighted_gram = xb.T @ (xb * pb[:, c, None])
                h += weighted_gram * (w[:, c, None] * w[None, :, c])
            h -= projected.T @ projected
    h /= n
    return gradient, ops.diag(h) if mode == "diagonal" else 0.5 * (h + h.T)
