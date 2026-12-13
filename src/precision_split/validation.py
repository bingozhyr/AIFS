"""Input ownership and numerical domain checks."""
import torch


def ising_tensor(matrix, device=None):
    original = torch.as_tensor(matrix)
    if original.layout != torch.strided or original.is_complex() or original.dtype == torch.bool:
        raise ValueError("Expected a dense real Ising matrix")
    target = original.device if device is None else torch.device(device)
    if target.type not in {"cpu", "cuda"}:
        raise ValueError("Only CPU and CUDA devices are supported")
    value = original.detach().to(device=target, dtype=torch.float64).contiguous()
    if value.ndim != 2 or value.shape[0] != value.shape[1] or value.shape[0] == 0:
        raise ValueError("Expected a nonempty square Ising matrix")
    if not bool(torch.isfinite(value).all()):
        raise ValueError("Ising matrix must be finite")
    if not torch.equal(value, value.T):
        raise ValueError("Ising matrix must be symmetric; symmetrize explicitly if appropriate")
    if bool(torch.count_nonzero(value.diagonal())):
        raise ValueError("Ising diagonal must be zero (remove its constant energy explicitly)")
    return value
