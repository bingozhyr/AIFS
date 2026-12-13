"""CPU precision adaptation, spin restoration, and original-energy reranking."""
import logging
import numpy as np
from .ising import to_ising

LOGGER = logging.getLogger(__name__)


def augmented_ising(q, c):
    import torch
    h, j = to_ising(np.asarray(q), np.asarray(c))
    matrix = np.zeros((len(c) + 1, len(c) + 1))
    matrix[:-1, :-1] = -j / 2
    matrix[:-1, -1] = matrix[-1, :-1] = -h / 2
    return torch.from_numpy(matrix)


def restore_candidates(plan, returned, conflict_policy):
    import torch
    if returned is None:
        raise RuntimeError("No split spin candidates returned")
    spins = torch.as_tensor(returned, device="cpu")
    if spins.ndim == 1:
        spins = spins.unsqueeze(0)
    if spins.ndim != 2 or not len(spins) or spins.shape[1] != len(plan.matrix):
        raise ValueError("Malformed split spin candidates")
    restored = plan.restore_spins(spins, vote=conflict_policy == "vote")
    repaired = int((plan.expand_spins(restored) != spins).any(dim=1).sum())
    if repaired:
        LOGGER.warning("Split-copy conflicts repaired in %d/%d candidates", repaired, len(spins))
    return (restored[:, :-1] * restored[:, -1, None] + 1).to(torch.float64) / 2, repaired


def solve_quantized(q, c, initial, seed, ops, config):
    import torch
    import precision_split
    from .solvers import fastsa
    matrix = augmented_ising(ops.numpy(q), ops.numpy(c))
    info = dict(backend=config.backend, precision_split_version=precision_split.__version__)
    if not bool(matrix.any()):
        return ops.copy(initial)[None, :], dict(info, zero_qubo=True)
    plan = precision_split.adapt_precision(matrix, config.precision.precision_config("cpu"))
    info["precision"] = plan.metadata()
    if not bool(plan.matrix.any()):
        return ops.copy(initial)[None, :], dict(info, zero_quantized_qubo=True)
    if config.backend == "kaiwu_cim":
        from .cim import solve_cim
        returned, detail = solve_cim(plan.matrix, seed, config)
    else:
        original = torch.from_numpy(np.r_[ops.numpy(initial) * 2 - 1, 1]).to(torch.int8)
        expanded = plan.expand_spins(original)
        returned, detail = fastsa(plan.matrix.numpy(), expanded.numpy(), seed, config)
    info.update(detail)
    info["backend"] = config.backend
    candidates, repaired = restore_candidates(plan, returned, config.precision.conflict_policy)
    info.update(returned_candidates=len(candidates), repaired_candidates=repaired)
    if config.backend == "kaiwu_cim":
        info.update(requested_samples=config.reads, sample_count_mismatch=len(candidates)!=config.reads)
        if info["sample_count_mismatch"]:
            LOGGER.warning("Requested %d samples, received %d; keeping all valid solutions",
                           config.reads, len(candidates))
    return ops.array(candidates.numpy()), info
