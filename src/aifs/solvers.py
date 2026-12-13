"""One annealing implementation: the bundled Kaiwu FastSA binary backend."""
import itertools
from dataclasses import replace
import numpy as np
from .ising import to_ising, beta_range, cooling_schedule
from .config import QUANTIZED_BACKENDS, resolve_solver_backend


def iteration_seed(base, iteration):
    return int(np.random.SeedSequence([int(base), int(iteration)]).generate_state(
        1, dtype=np.uint32)[0]) % (2**31 - 1)


def fastsa(matrix, initial_spins, seed, config):
    """Solve the augmented symmetric Ising matrix; optional random initialization."""
    import kaiwu as kw
    matrix = np.ascontiguousarray(matrix, dtype=np.float64)
    hot, cold, alpha, betas = cooling_schedule(
        *beta_range(-2 * matrix[:-1, -1], -2 * matrix[:-1, :-1]), config.temperatures)
    optimizer = kw.classical.FastSimulatedAnnealingOptimizer(
        initial_temperature=hot, cutoff_temperature=cold, alpha=alpha,
        iterations_per_t=config.sweeps_per_temperature, size_limit=config.reads,
        rand_seed=int(seed), process_num=config.process_num, thread_num=config.thread_num)
    kwargs = dict(negtail_flip=False, sort_solution=False)
    if initial_spins is not None:
        initial_spins = np.asarray(initial_spins)
        kwargs["init_solution"] = np.ascontiguousarray(
            np.tile(initial_spins[:-1] * initial_spins[-1], (config.reads, 1)), dtype=np.int8)
    returned = optimizer.solve(matrix, **kwargs)
    if returned is None:
        raise RuntimeError("Kaiwu FastSA returned no solutions")
    spins = np.atleast_2d(returned)
    if not len(spins) or spins.shape[1] != len(matrix) or not np.isin(spins, [-1, 1]).all():
        raise ValueError("Malformed Kaiwu spin candidates")
    return spins, dict(backend="kaiwu", returned_candidates=len(spins),
        initial_temperature=hot, cutoff_temperature=cold, alpha=alpha,
        scheduled_temperature_points=len(betas))


def solve_kaiwu(q, c, initial, seed, config):
    h, j = to_ising(q, c)
    if not np.any(h) and not np.any(j):
        return initial[None, :], dict(backend="kaiwu", returned_candidates=1, zero_qubo=True)
    matrix = np.zeros((len(h) + 1, len(h) + 1))
    matrix[:-1, :-1] = -j / 2
    matrix[:-1, -1] = matrix[-1, :-1] = -h / 2
    spins, info = fastsa(matrix, np.r_[initial * 2 - 1, 1], seed, config)
    return (spins[:, :-1] * spins[:, -1, None] + 1) / 2, info


def solve(q, c, initial, seed, ops, config):
    config = replace(config, backend=resolve_solver_backend(config.backend, ops.device))
    if q.shape != (len(initial), len(initial)) or c.shape != initial.shape:
        raise ValueError("Invalid QUBO dimensions")
    if not ops.finite(q) or not ops.finite(c):
        raise FloatingPointError("Nonfinite QUBO")
    if config.backend == "exact":
        if len(initial) > 16:
            raise ValueError("Test-only enumeration is limited to 16 variables")
        candidates = ops.array(list(itertools.product((0., 1.), repeat=len(initial))))
        info = dict(backend="exact", returned_candidates=len(candidates))
    elif config.backend in QUANTIZED_BACKENDS:
        from .quantized import solve_quantized
        candidates, info = solve_quantized(q, c, initial, seed, ops, config)
    else:
        candidates, info = solve_kaiwu(ops.numpy(q), ops.numpy(c), ops.numpy(initial), seed, config)
        candidates = ops.array(candidates)
    if not len(candidates) or not ops.finite(candidates):
        raise RuntimeError("No finite candidates")
    if not bool(((candidates == 0) | (candidates == 1)).all()):
        raise ValueError("Nonbinary candidate")
    energies = .5 * ops.sum((candidates @ q) * candidates, axis=1) + candidates @ c
    best = ops.argmin(energies)
    info.update(seed=seed, returned_best_energy=float(energies[best]), reads=config.reads,
                nominal_temperature_intervals=config.temperatures,
                sweeps_per_temperature=config.sweeps_per_temperature, solver_device="cpu")
    return ops.copy(candidates[best]), info


def separable(q, c, initial, seed, ops, config):
    """Exact minimizer for diagonal/first-order L0 ablations only."""
    a, b = ops.numpy(q), ops.numpy(c)
    if not np.allclose(a, np.diag(np.diag(a)), atol=1e-12, rtol=0):
        raise ValueError("The separable solver cannot discard off-diagonal interactions")
    chosen = (.5 * np.diag(a) + b < 0).astype(float)
    return ops.array(chosen), dict(backend="analytic", seed=seed)
