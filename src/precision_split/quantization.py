"""Deterministic signed coefficient scaling and integer rounding."""
import math

import torch

from .types import MultiplierSearchLimitError, PrecisionInfo


def _exact_multiplier(matrix, bits, max_trials):
    absolute = matrix.abs()
    nonzero = absolute[absolute > 1e-10]
    if nonzero.numel() == 0:
        return None
    normalizer = float(nonzero.min())
    normalized_max = float((matrix / normalizer).abs().max())
    upper = math.floor(2**(bits-1) / normalized_max) + 1
    for factor in range(1, upper):
        if max_trials is not None and factor > max_trials:
            raise MultiplierSearchLimitError(
                "Exact multiplier search limit reached; increase max_multiplier_trials explicitly")
        scaled = matrix * factor / normalizer
        if torch.equal(torch.round(scaled), torch.round(scaled, decimals=8)):
            rounded_max = float(torch.round(scaled.max()))
            for width in range(1, bits):
                if rounded_max != 2**width and factor < math.floor(2**width / normalized_max) + 1:
                    return width+1, factor/normalizer
    return None


def quantize(matrix, bits, *, max_multiplier_trials=4096, quantization_mode="standard"):
    """Scale FP64 coefficients to integers, optionally skipping exact-scale search.

    ``round`` uses the signed range's maximum-absolute-value scale directly.
    Source-precision search and variable splitting remain separate stages.
    """
    if quantization_mode not in ("standard", "round"):
        raise ValueError("quantization_mode must be 'standard' or 'round'")
    maximum = float(matrix.abs().max())
    if maximum == 0:
        return torch.zeros_like(matrix, dtype=torch.int64), PrecisionInfo(2, 1.0, False)
    exact = (_exact_multiplier(matrix, bits, max_multiplier_trials)
             if quantization_mode == "standard" else None)
    if exact is None:
        multiplier = (2**(bits-1)-1) / maximum
        info = PrecisionInfo(None, multiplier, True)
    else:
        width, multiplier = exact
        info = PrecisionInfo(width, multiplier, False)
    if not math.isfinite(multiplier):
        raise ValueError("Scaling factor overflows float64; rescale the input explicitly")
    result = torch.round(matrix * multiplier).to(torch.int64)
    return result, info


def minimum_increment(matrix):
    values = torch.unique(matrix)
    return 1.0 if values.numel() < 2 else float(torch.diff(values).min())
