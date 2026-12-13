"""Descending or legacy source-precision search without over-cap allocation."""
import torch

from .quantization import minimum_increment, quantize
from .splitting import materialize, plan_split, resolve_planning_backend
from .types import NoFeasiblePrecisionError, PrecisionConfig, PrecisionPlan, SearchAttempt, SizeLimitError
from .validation import ising_tensor


@torch.no_grad()
def adapt_precision(matrix, config=None, *, device=None):
    """Return a feasible precision/split plan on CPU.

    By default, check every integer precision from max_precision down to
    start_precision until the fixed split policy finds a feasible layout.
    Legacy coarse/fine search is opt-in and may miss nonmonotone feasible points.
    Both modes allocate an expanded matrix after selecting a feasible candidate.

    The legacy minimum-gap increment can differ from the integer lattice's GCD.
    In that case materialization rounds coefficients to that increment again;
    metadata.adjusted_on_increment_grid reports whether this occurs. When all
    copies agree, splitting preserves the increment-grid energy up to the
    constant copy-penalty offset. Quantization and grid rounding determine its
    approximation to the original floating-point objective.
    """
    cfg = PrecisionConfig() if config is None else config
    if not isinstance(cfg, PrecisionConfig):
        raise TypeError("config must be a PrecisionConfig")
    value = ising_tensor(matrix, device)
    planning_backend = resolve_planning_backend(value, cfg.planning_backend)
    if len(value) > cfg.max_size:
        raise SizeLimitError("Original matrix already exceeds max_size")
    history = []

    def evaluate(bits, phase):
        adjusted, info = quantize(
            value, bits, max_multiplier_trials=cfg.max_multiplier_trials,
            quantization_mode=cfg.quantization_mode)
        increment = minimum_increment(adjusted)
        adjusted_float = adjusted.to(torch.float64)
        layout = plan_split(
            adjusted_float, cfg.target_precision, increment, planning_backend=planning_backend)
        feasible = layout.size <= cfg.max_size
        history.append(SearchAttempt(bits, layout.size, feasible, phase,
                                     layout.strategy, layout.maximum_pruned))
        if not feasible:
            return None
        return adjusted, info, adjusted_float, layout, bits

    best = None
    if cfg.search_mode == "max_feasible":
        for bits in range(cfg.max_precision, cfg.start_precision-1, -1):
            best = evaluate(bits, "descending")
            if best is not None:
                break
    else:
        previous, bits = None, cfg.start_precision
        while True:
            candidate = evaluate(bits, "coarse")
            if candidate is not None:
                best, previous = candidate, bits
                if bits == cfg.max_precision:
                    break
                bits = min(bits+cfg.precision_step, cfg.max_precision)
                continue
            if previous is not None:
                for fine in range(previous+1, bits):
                    candidate = evaluate(fine, "fine")
                    if candidate is None:
                        break
                    best = candidate
            break
    if best is None:
        raise NoFeasiblePrecisionError(history)
    adjusted, info, adjusted_float, layout, bits = best
    output, tail = materialize(
        adjusted_float, layout, cfg.target_precision, cfg.block_rows, cfg.max_matrix_bytes)
    return PrecisionPlan(output, layout.counts, tail, layout.increment, layout.strategy,
                         layout.maximum_pruned, bits, cfg.target_precision, adjusted,
                         info, tuple(history), search_mode=cfg.search_mode,
                         planning_backend=planning_backend, quantization_mode=cfg.quantization_mode)
