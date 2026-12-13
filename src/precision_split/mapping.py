"""Vectorized spin expansion and explicit conflicting-copy restoration."""
import torch

from .types import SplitConflictError


def _spins(spins, width, device):
    value = torch.as_tensor(spins, device=device)
    if value.ndim < 1 or value.shape[-1] != width:
        raise ValueError(f"Expected last spin dimension {width}")
    if not bool(((value == 1) | (value == -1)).all()):
        raise ValueError("Spins must be -1 or +1 (not 0/1 supports)")
    return value.to(torch.int8)


def expand_spins(spins, counts):
    value = _spins(spins, len(counts), counts.device)
    return torch.repeat_interleave(value, counts, dim=-1, output_size=int(counts.sum()))


def restore_spins(spins, counts, *, vote=False):
    value = _spins(spins, int(counts.sum()), counts.device)
    prefix = torch.cat([torch.zeros((*value.shape[:-1],1),dtype=torch.int64,device=value.device),
                        (value > 0).to(torch.int64).cumsum(dim=-1)], dim=-1)
    ends = counts.cumsum(dim=0)
    positive = prefix[..., ends]-prefix[..., ends-counts]
    conflicts = (positive > 0) & (positive < counts)
    if not vote and bool(conflicts.any()):
        raise SplitConflictError("Split copies disagree; set vote=True explicitly for majority repair")
    # A tied vote maps to -1, matching the default SDK vote convention.
    return torch.where(positive*2 > counts, 1, -1).to(torch.int8)
