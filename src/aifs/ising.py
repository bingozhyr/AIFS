"""Vectorized CPU Ising conversion and Neal-equivalent dense temperature bounds."""

import math
import numpy as np


def to_ising(q, c):
    q = 0.5 * (q + q.T)
    j = q / 4.0
    np.fill_diagonal(j, 0.0)
    h = q.sum(axis=1) / 4.0 + c / 2.0
    return h, j


def beta_range(h, j):
    h_abs, j_abs = np.abs(h), np.abs(j)
    if not np.any(h_abs) and not np.any(j_abs):
        return 0.1, 1.0
    maximum = float((h_abs + j_abs.sum(axis=1)).max())
    per_variable = np.minimum(
        np.where(h_abs > 0, h_abs, np.inf), np.where(j_abs > 0, j_abs, np.inf).min(axis=1)
    )
    minimum = float(per_variable.min())
    degeneracy = int(np.count_nonzero(per_variable == minimum))
    return math.log(2.0) / (2 * maximum), math.log(degeneracy / 0.01) / (2 * minimum)


def cooling_schedule(beta_hot, beta_cold, nominal_intervals):
    hot, cold = 1.0 / beta_hot, 1.0 / beta_cold
    if not (0 < cold <= hot and np.isfinite(hot + cold)):
        raise ValueError("Invalid temperature bounds")
    alpha = 0.99 if np.isclose(hot, cold) else float((cold / hot) ** (1.0 / nominal_intervals))
    alpha = min(max(alpha, np.finfo(float).tiny), 0.999999999999)
    values, temperature = [], hot
    while temperature >= cold:
        values.append(1.0 / temperature)
        temperature *= alpha
        if len(values) > max(10000, nominal_intervals + 100):
            raise RuntimeError("Cooling schedule did not terminate")
    return hot, cold, alpha, np.asarray(values)
