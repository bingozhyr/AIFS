"""One nonmonotone controller shared by CPU and GPU numerical implementations."""

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

from .arrays import Arrays
from .continuous import fit_numpy, fit_torch
from .curvature import gradient_curvature
from .objectives import objective, regularize_qubo
from .solvers import solve, iteration_seed
from .support import control_support


@dataclass
class State:
    weights: object
    intercept: object
    support: object
    objective: float

    def clone(self, ops):
        return State(
            ops.copy(self.weights), ops.copy(self.intercept), ops.copy(self.support), self.objective
        )


class Trainer:
    def __init__(self, config, solver=solve):
        self.config = config.resolved().validate()
        self.solver = solver

    def fit(self, x_numpy, y_numpy, trace_path=None, observer=None):
        cfg = self.config
        ops = Arrays(cfg.runtime)
        trace = None
        if trace_path is not None:
            path = Path(trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            trace = path.open("w", buffering=1)
        trajectory, continuous_records, solver_records = [], [], []
        try:
            x = ops.array(x_numpy)
            y = ops.array(y_numpy, integer=cfg.task == "classification")
            s = ops.ones(x.shape[1])
            needs_gram = cfg.task == "regression" and cfg.curvature == "full"
            gram = x.T @ x / len(x) if needs_gram else None
            fit_head = fit_torch if ops.torch else fit_numpy

            def fit_continuous(support, previous, iteration):
                w, b, record = fit_head(x, y, support, previous, cfg, ops)
                if not ops.finite(w) or not ops.finite(b):
                    raise FloatingPointError("Nonfinite continuous fit")
                continuous_records.append(dict(record, iteration=iteration, k=int(support.sum())))
                return w, b

            def evaluate(w, b, support):
                value = objective(x, y, w, b, support, cfg, ops)
                if not math.isfinite(value):
                    raise FloatingPointError("Nonfinite original objective")
                return value

            w, b = fit_continuous(s, None, 0)
            current = State(w, b, s, evaluate(w, b, s))
            best = current.clone(ops)
            iteration, best_iteration, stale = 0, 0, 0

            def record(previous, changes, improvement, significant):
                row = dict(
                    iteration=iteration,
                    current_objective=current.objective,
                    best_objective=best.objective,
                    current_k=int(current.support.sum()),
                    best_k=int(best.support.sum()),
                    best_iteration=best_iteration,
                    stale_iterations=stale,
                    support_changes=changes,
                    delta_from_previous=current.objective - previous,
                    improvement_over_previous_best=improvement,
                    significant_best_improvement=significant,
                    accepted=True,
                )
                trajectory.append(row)
                if trace is not None:
                    trace.write(json.dumps(row, allow_nan=False) + "\n")
                if observer is not None:
                    observer(dict(row), ops.numpy(current.weights * current.support[:, None]),
                             ops.numpy(current.intercept))

            record(current.objective, 0, 0.0, False)
            stop_reason = "max_iter"
            while cfg.max_iter is None or iteration < cfg.max_iter:
                g, h = gradient_curvature(
                    x,
                    y,
                    current.weights,
                    current.intercept,
                    current.support,
                    cfg.task,
                    cfg.curvature,
                    ops,
                    gram,
                    cfg.runtime.curvature_chunk_rows,
                )
                q = 0.5 * (h + h.T)
                c = g - q @ current.support
                q, c = regularize_qubo(q, c, current.support, cfg)
                solver_config = cfg.sa
                if cfg.sa.backend == "kaiwu_cim":
                    solver_config = replace(cfg.sa, cim=replace(
                        cfg.sa.cim,
                        task_name_prefix=f"{cfg.sa.cim.task_name_prefix}_i{iteration + 1:04d}",
                    ))
                proposed, solver_info = self.solver(
                    q, c, current.support, iteration_seed(cfg.sa.seed, iteration), ops, solver_config
                )
                solver_records.append(dict(solver_info, iteration=iteration + 1))
                new_s = control_support(
                    current.support, proposed, q, c, current.weights, cfg, ops
                )
                changes = int((new_s != current.support).sum())
                new_w, new_b = fit_continuous(new_s, current.weights, iteration + 1)
                value = evaluate(new_w, new_b, new_s)
                previous = current.objective
                improvement = best.objective - value
                significant = improvement > 0 and improvement >= cfg.tolerance
                # Advancing uphill is intentional; checkpoint selection is independent.
                current = State(new_w, new_b, new_s, value)
                iteration += 1
                if improvement > 0:
                    best, best_iteration = current.clone(ops), iteration
                stale = 0 if significant else stale + 1
                record(previous, changes, improvement, significant)
                if stale >= cfg.patience:
                    stop_reason = "best_objective_patience"
                    break
            final = evaluate(best.weights, best.intercept, best.support)
            if not math.isclose(final, best.objective, rel_tol=1e-12, abs_tol=1e-12):
                raise AssertionError("Best-state restoration failed")
            metadata = dict(
                iterations=iteration,
                best_iteration=best_iteration,
                stop_reason=stop_reason,
                final_objective=final,
                last_objective=current.objective,
                last_k=int(current.support.sum()),
                k=int(best.support.sum()),
                effective_ridge=cfg.effective_ridge(len(x)),
                continuous_fits=continuous_records,
                solver_calls=solver_records,
            )
            # Export only final small arrays. No training arrays/Gram survive the fit.
            return (
                dict(
                    coef=ops.numpy(best.weights * best.support[:, None]),
                    latent_coef=ops.numpy(best.weights),
                    intercept=ops.numpy(best.intercept),
                    support=ops.numpy(best.support).astype(bool),
                ),
                metadata,
                trajectory,
            )
        finally:
            if trace is not None:
                trace.close()
