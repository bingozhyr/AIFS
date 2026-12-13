"""Equivalent split-policy pruning and blockwise coefficient materialization."""
from dataclasses import dataclass
import math

import numpy as np
import torch

from .quantization import minimum_increment
from .types import PrecisionConfig, PrecisionError, SizeLimitError, SplitResult
from .validation import ising_tensor


@dataclass
class SplitLayout:
    counts: torch.Tensor
    size: int
    increment: float
    strategy: str
    maximum_pruned: bool


def _maximum_counts(normalized, cutoff):
    n = len(normalized)
    total = n
    if total >= cutoff:
        return None
    counts = np.ones(n, dtype=np.int64)
    host_counts = [1] * n
    working, comparison = normalized.copy(), np.sqrt(normalized)
    for _ in range(n+1):
        i, j = divmod(int(np.argmax(comparison)), n)
        value = float(working[i, j])
        if value <= 1:
            return counts
        copies = int(np.ceil(np.sqrt(value))) if host_counts[i] == host_counts[j] == 1 else math.ceil(value)
        changed = False
        for index in (i, j):
            if host_counts[index] == 1:
                working[index, :] /= copies
                working[:, index] /= copies
                comparison[index, :] = working[index, :]
                comparison[:, index] = working[:, index]
                counts[index] = copies
                host_counts[index] = copies
                total += copies-1
                changed = True
                # Counts never shrink; a size tie favors the column policy.
                if total >= cutoff:
                    return None
        if not changed:
            raise PrecisionError("Maximum-entry split policy made no progress")
    raise PrecisionError("Maximum-entry split policy exceeded its variable bound")


def _column_counts(normalized):
    n = len(normalized)
    excess = np.maximum(normalized, 1)
    column_sum = excess.sum(axis=0)
    counts = np.ones(n, dtype=np.int64)
    minimum = counts.copy()
    for _ in range(n+1):
        index = int(np.argmax(column_sum))
        value = float(excess[index].max())
        if value <= 1:
            return np.maximum(minimum, counts)
        copies = min(int(np.sqrt(column_sum[index])), int(value))
        copies = max(int(minimum[index]), copies)
        column_sum -= excess[index]
        counts[index] = copies
        excess[index] /= copies
        minimum = np.maximum(minimum, np.ceil(excess[index]).astype(np.int64))
        column_sum[index] = 0
        excess[index] = 0
        excess[:, index] = 0
    raise PrecisionError("Column split policy exceeded its variable bound")


def resolve_planning_backend(matrix, planning_backend="auto"):
    if planning_backend not in ("auto", "cpu") or matrix.is_cuda:
        raise ValueError("This distribution uses CPU precision planning only")
    return "cpu"


def plan_split(matrix, target_precision, increment, *, planning_backend="auto"):
    planning_backend = resolve_planning_backend(matrix, planning_backend)
    # Sequential policy choices retain the original NumPy reduction order.
    host = matrix.detach().cpu().numpy()
    normalized = np.abs(host)/(2**(target_precision-1)-1)/increment
    if not np.isfinite(normalized).all() or float(normalized.max()) > 2**31:
        raise ValueError("Coefficient/increment range is outside the supported planning domain")
    column = _column_counts(normalized)
    size = int(column.sum())
    maximum = _maximum_counts(normalized, cutoff=size)
    if maximum is not None and int(maximum.sum()) < size:
        return SplitLayout(torch.as_tensor(maximum, device=matrix.device), int(maximum.sum()), increment, "maximum", False)
    return SplitLayout(torch.as_tensor(column, device=matrix.device), size, increment, "column", maximum is None)


def materialize(matrix, layout, target_precision, block_rows, max_matrix_bytes):
    n, counts, increment = layout.size, layout.counts, layout.increment
    output_bytes = n*n*8
    if output_bytes > max_matrix_bytes:
        raise SizeLimitError(f"Dense output requires {output_bytes} bytes, limit={max_matrix_bytes}")
    tail = torch.cumsum(counts, dim=0)-1
    if n == len(counts):
        result = torch.round(matrix/increment)*increment
        result.diagonal().zero_()
        return result, tail
    parents = torch.repeat_interleave(torch.arange(len(counts), device=matrix.device), counts, output_size=n)
    offsets = torch.arange(n, device=matrix.device)-(tail-counts+1)[parents]
    inverse = 1.0/counts.to(matrix.dtype)
    abs_original = matrix.abs()/increment
    factor_original = counts[:, None]*counts[None, :]
    delta_original = torch.ceil(abs_original/factor_original-1e-8)*factor_original-abs_original
    result = torch.empty((n, n), dtype=torch.float64, device=matrix.device)
    pj, nj, oj = parents[None, :], counts[parents][None, :], offsets[None, :]
    for begin in range(0, n, block_rows):
        end = min(n, begin+block_rows)
        pi = parents[begin:end, None]
        ni, oi = counts[pi], offsets[begin:end, None]
        position = torch.where(pi < pj, oi*nj+oj, oj*ni+oi)
        coefficient = matrix[pi, pj]
        factor = inverse[pi]*inverse[pj]
        ceiling = torch.ceil((coefficient*factor).abs()/increment-1e-8)
        delta = delta_original[pi, pj]
        magnitude = (ceiling-(delta-ceiling*position).clamp_min(0)).clamp_min(0)
        values = magnitude*((coefficient > 0).to(matrix.dtype)*2-1)
        values = torch.where(pi == pj, float(2**(target_precision-1)-1), values)
        result[begin:end] = torch.round(values)*increment
    result.diagonal().zero_()
    return result, tail


@torch.no_grad()
def split_ising(matrix, *, target_precision=14, min_increment=None, max_size=4096,
                block_rows=256, max_matrix_bytes=512*1024**2, device=None,
                planning_backend="auto"):
    """Split an already integer-grid Ising matrix using the default copy penalty.

    Coefficients must be integer multiples of min_increment. The output uses
    the default copy penalty and integer rounding.
    """
    cfg = PrecisionConfig(target_precision=target_precision, max_size=max_size,
                          block_rows=block_rows, max_matrix_bytes=max_matrix_bytes,
                          planning_backend=planning_backend)
    value = ising_tensor(matrix, device)
    increment = minimum_increment(value) if min_increment is None else float(min_increment)
    if not math.isfinite(increment) or increment <= 0:
        raise ValueError("min_increment must be finite and positive")
    grid = value/increment
    if not torch.allclose(grid, torch.round(grid), rtol=0, atol=1e-8):
        raise ValueError("Coefficients must lie on the requested integer increment grid")
    layout = plan_split(value, target_precision, increment, planning_backend=planning_backend)
    if layout.size > cfg.max_size:
        raise SizeLimitError(f"Split size {layout.size} exceeds max_size={cfg.max_size}")
    result, tail = materialize(value, layout, target_precision, block_rows, max_matrix_bytes)
    return SplitResult(result, layout.counts, tail, increment, layout.strategy, layout.maximum_pruned)
