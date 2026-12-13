"""Public configuration, results and explicit failure types."""
from dataclasses import asdict, dataclass
from numbers import Integral

import torch


class PrecisionError(RuntimeError):
    """A requested precision transformation cannot be completed safely."""


class SizeLimitError(PrecisionError):
    pass


class MultiplierSearchLimitError(PrecisionError):
    pass


class SplitConflictError(PrecisionError):
    pass


class NoFeasiblePrecisionError(PrecisionError):
    def __init__(self, history):
        self.history = tuple(history)
        super().__init__(f"No feasible source precision; attempts={self.history}")


@dataclass(frozen=True)
class PrecisionConfig:
    target_precision: int = 14
    max_size: int = 1001
    start_precision: int | None = None
    max_precision: int = 32
    precision_step: int = 4
    block_rows: int = 256
    max_matrix_bytes: int = 512 * 1024**2
    max_multiplier_trials: int | None = 4096
    search_mode: str = "max_feasible"
    planning_backend: str = "auto"
    quantization_mode: str = "standard"

    def __post_init__(self):
        if self.quantization_mode not in ("standard", "round"):
            raise ValueError("quantization_mode must be 'standard' or 'round'")
        if self.planning_backend not in ("auto", "cpu"):
            raise ValueError("planning_backend must be 'auto' or 'cpu'")
        if self.search_mode not in ("max_feasible", "legacy"):
            raise ValueError("search_mode must be 'max_feasible' or 'legacy'")
        if self.start_precision is None:
            object.__setattr__(self, "start_precision", self.target_precision)
        for name in ["target_precision", "start_precision", "max_precision"]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or not 2 <= value <= 32:
                raise ValueError(f"{name} must be an integer in [2, 32]")
        if self.max_precision < self.start_precision:
            raise ValueError("max_precision must be >= start_precision")
        for name in ["max_size", "precision_step", "block_rows", "max_matrix_bytes"]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        limit = self.max_multiplier_trials
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1):
            raise ValueError("max_multiplier_trials must be positive or None")


@dataclass(frozen=True)
class PrecisionInfo:
    exact_precision: int | None
    multiplier: float
    rounded: bool


@dataclass(frozen=True)
class SearchAttempt:
    source_precision: int
    split_size: int
    feasible: bool
    phase: str
    strategy: str
    maximum_strategy_pruned: bool


@dataclass
class SplitResult:
    matrix: torch.Tensor
    counts: torch.Tensor
    last_var_idx: torch.Tensor
    increment: float
    strategy: str
    maximum_strategy_pruned: bool

    def expand_spins(self, spins):
        from .mapping import expand_spins
        return expand_spins(spins, self.counts)

    def restore_spins(self, spins, *, vote=False):
        from .mapping import restore_spins
        return restore_spins(spins, self.counts, vote=vote)

    def numpy(self):
        """Explicit device-to-host conversion; returns (matrix, last_var_idx)."""
        return self.matrix.detach().cpu().numpy(), self.last_var_idx.detach().cpu().numpy()


@dataclass
class PrecisionPlan(SplitResult):
    source_precision: int
    target_precision: int
    adjusted_matrix: torch.Tensor
    precision_info: PrecisionInfo
    history: tuple[SearchAttempt, ...]
    search_mode: str = "max_feasible"
    planning_backend: str = "cpu"
    quantization_mode: str = "standard"

    def metadata(self):
        grid = self.adjusted_matrix.to(torch.float64) / self.increment
        return dict(source_precision=self.source_precision,
                    quantization_mode=self.quantization_mode,
                    search_mode=self.search_mode,
                    planning_backend=self.planning_backend,
                    target_precision=self.target_precision,
                    original_size=len(self.counts), split_size=len(self.matrix),
                    increment=self.increment, strategy=self.strategy,
                    maximum_strategy_pruned=self.maximum_strategy_pruned,
                    device=str(self.matrix.device), dtype=str(self.matrix.dtype),
                    adjusted_on_increment_grid=bool(torch.equal(grid, torch.round(grid))),
                    precision_info=asdict(self.precision_info),
                    history=[asdict(row) for row in self.history])
