"""Bridge neural AIFS QUBOs to the Kaiwu FastSA adapter shared with GLMs."""
from dataclasses import dataclass
import torch
from aifs import SAConfig, SplitConfig, RuntimeConfig
from aifs.arrays import Arrays
from aifs.solvers import solve


@dataclass(frozen=True)
class QUBOSolverConfig:
    backend: str = "sa"
    sa_num_reads: int = 32
    sa_num_sweeps: int = 300
    target_precision: int = 14
    max_size: int = 1123
    max_precision: int = 32
    quantization_mode: str = "standard"
    precision_search: str = "legacy"


def solve_torch_qubo(*, linear, quadratic, initial_mask, config, seed):
    if config.backend not in {"sa", "split_sa"}:
        raise ValueError("Neural annealing supports only Kaiwu FastSA or precision-adapted FastSA")
    runtime = RuntimeConfig(numerical_backend="numpy", device="cpu", cpu_threads=1)
    ops = Arrays(runtime)
    cfg = SAConfig(backend=config.backend, reads=config.sa_num_reads,
        temperatures=config.sa_num_sweeps, seed=int(seed or 0),
        precision=SplitConfig(target_precision=config.target_precision, max_size=config.max_size,
            max_precision=config.max_precision, quantization_mode=config.quantization_mode,
            search_mode=config.precision_search, max_multiplier_trials=None,
            conflict_policy="vote"))
    chosen, _ = solve(quadratic.detach().cpu().double().numpy(),
        linear.detach().cpu().double().numpy(), initial_mask.detach().cpu().double().numpy(),
        int(seed or 0), ops, cfg)
    return torch.as_tensor(chosen, device=linear.device, dtype=linear.dtype)
