"""Continuous GLM fitting; keep excluded latent weights for later re-entry."""

import warnings
import math
import numpy as np


def _fit_numpy_logistic_unlimited(x, y, outputs, alpha, config):
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    n, d = x.shape
    ridge = (alpha if alpha > 0 else 1e-12) / n
    rows = np.arange(n)

    def loss_gradient(flat):
        params = flat.reshape(d + 1, outputs)
        logits = x @ params[:-1] + params[-1]
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - logsumexp(shifted, axis=1, keepdims=True)
        value = -log_probs[rows, y].mean() + 0.5 * ridge * np.square(params[:-1]).sum()
        residual = np.exp(log_probs)
        residual[rows, y] -= 1
        residual /= n
        grad = np.empty_like(params)
        grad[:-1] = x.T @ residual + ridge * params[:-1]
        grad[-1] = residual.sum(axis=0)
        if not np.isfinite(value) or not np.isfinite(grad).all():
            raise FloatingPointError("Nonfinite continuous Logistic objective/gradient")
        return value, grad.ravel()

    # sklearn rejects max_iter=None and hides SciPy's maxfun. Use the same
    # L-BFGS-B solver with both total budgets disabled, retaining line-search safeguards.
    result = minimize(
        loss_gradient,
        np.zeros((d + 1) * outputs),
        method="L-BFGS-B",
        jac=True,
        options=dict(
            maxiter=math.inf,
            maxfun=math.inf,
            maxls=50,
            gtol=config.tolerance,
            ftol=64 * np.finfo(float).eps,
        ),
    )
    value, grad = loss_gradient(result.x)
    grad_norm = float(np.abs(grad).max())
    messages = []
    if not result.success:
        messages.append(f"L-BFGS-B stopped without convergence: {result.message}")
    elif grad_norm > config.tolerance:
        messages.append("L-BFGS-B stopped on objective tolerance before gradient tolerance")
    for message in messages:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    params = result.x.reshape(d + 1, outputs)
    info = dict(
        solver="scipy_lbfgsb",
        iterations=int(result.nit),
        evaluations=int(result.nfev),
        max_iter=None,
        warnings=messages,
        effective_ridge=alpha,
        gradient_inf_norm=grad_norm,
        gradient_converged=grad_norm <= config.tolerance,
        objective=float(value),
        optimizer_success=bool(result.success),
        optimizer_status=int(result.status),
        stop_reason=str(result.message),
    )
    return params[:-1], params[-1].copy(), info


def fit_numpy(x, y, s, previous_w, config, ops):
    from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression

    active = np.flatnonzero(s)
    outputs = y.shape[1] if config.task == "regression" else int(y.max()) + 1
    w = np.zeros((x.shape[1], outputs)) if previous_w is None else previous_w.copy()
    alpha = config.effective_ridge(len(x))
    if config.task == "classification" and config.continuous.max_iter is None:
        fitted, b, info = _fit_numpy_logistic_unlimited(
            x[:, active], y, outputs, alpha, config.continuous
        )
        w[active] = fitted
        return w, b, info
    if config.task == "regression":
        model = Ridge(alpha=alpha, fit_intercept=True) if alpha > 0 else LinearRegression()
    else:
        model = LogisticRegression(
            C=1.0 / alpha if alpha > 0 else 1e12,
            solver="lbfgs",
            max_iter=config.continuous.max_iter,
            tol=config.continuous.tolerance,
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x[:, active], y)
    w[active] = np.asarray(model.coef_).reshape(outputs, -1).T
    iterations = getattr(model, "n_iter_", None)
    info = dict(
        solver=type(model).__name__,
        iterations=0 if iterations is None else int(np.max(iterations)),
        warnings=[str(v.message) for v in caught],
        effective_ridge=alpha,
        max_iter=config.continuous.max_iter,
    )
    return w, np.atleast_1d(model.intercept_).copy(), info


def fit_torch(x, y, s, previous_w, config, ops):
    torch = ops.torch
    active = ops.indices(s != 0)
    xa = x[:, active]
    outputs = y.shape[1] if config.task == "regression" else int(y.max()) + 1
    w = ops.zeros((x.shape[1], outputs)) if previous_w is None else ops.copy(previous_w)
    alpha = config.effective_ridge(len(x))
    if config.task == "regression":
        xm, ym = xa.mean(dim=0), y.mean(dim=0)
        xc, yc = xa - xm, y - ym
        if alpha > 0:
            system = xc.T @ xc + alpha * ops.eye(len(active))
            factor = torch.linalg.cholesky(system)
            fitted = torch.cholesky_solve(xc.T @ yc, factor)
        else:
            # pinv also supports rank-deficient unregularized designs on CUDA.
            fitted = torch.linalg.pinv(xc) @ yc
        w[active] = fitted
        return (
            w,
            ym - xm @ fitted,
            dict(solver="torch_ridge", iterations=1, warnings=[], effective_ridge=alpha),
        )

    # Cold zero initialization matches the original independently fitted heads.
    params = ops.zeros((len(active) + 1, outputs)).requires_grad_(True)
    limit = config.continuous.max_iter
    optimizer = torch.optim.LBFGS(
        [params],
        lr=1.0,
        max_iter=math.inf if limit is None else limit,
        # Otherwise Torch derives an evaluation cap from max_iter.
        max_eval=math.inf if limit is None else None,
        tolerance_grad=config.continuous.tolerance,
        tolerance_change=config.continuous.change_tolerance,
        history_size=config.continuous.history_size,
        line_search_fn="strong_wolfe",
    )
    # The old sklearn C=1e12 branch uses a tiny penalty when requested alpha=0.
    actual_alpha = alpha if alpha > 0 else 1e-12

    def closure():
        optimizer.zero_grad(set_to_none=True)
        logits = xa @ params[:-1] + params[-1]
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss = loss + actual_alpha / (2 * len(x)) * params[:-1].square().sum()
        loss.backward()
        if not torch.isfinite(loss).item() or not torch.isfinite(params.grad).all().item():
            raise FloatingPointError("Nonfinite continuous Logistic objective/gradient")
        return loss

    optimizer.step(closure)
    final_loss = float(closure().detach())
    grad_norm = float(params.grad.abs().max())
    iterations = int(optimizer.state[params].get("n_iter", 0))
    evaluations = int(optimizer.state[params].get("func_evals", 0))
    if grad_norm <= config.continuous.tolerance:
        stop_reason = "gradient_tolerance"
    elif limit is not None and iterations >= limit:
        stop_reason = "max_iter"
    elif evaluations >= optimizer.param_groups[0]["max_eval"]:
        stop_reason = "max_eval"
    else:
        stop_reason = "optimizer_stagnation_or_line_search"
    messages = []
    if grad_norm > config.continuous.tolerance:
        messages.append(
            f"LBFGS stopped ({stop_reason}) before gradient tolerance; "
            f"gradient infinity norm={grad_norm:.6g}"
        )
        warnings.warn(messages[0], RuntimeWarning, stacklevel=2)
    w[active] = params[:-1].detach()
    return (
        w,
        params[-1].detach().clone(),
        dict(
            solver="torch_lbfgs",
            iterations=iterations,
            evaluations=evaluations,
            max_iter=limit,
            stop_reason=stop_reason,
            warnings=messages,
            gradient_inf_norm=grad_norm,
            gradient_converged=grad_norm <= config.continuous.tolerance,
            objective=final_loss,
            effective_ridge=alpha,
        ),
    )
