"""CPU coefficient scaling and splitting for precision-limited Ising matrices."""
from .search import adapt_precision
from .splitting import split_ising
from .types import (MultiplierSearchLimitError, NoFeasiblePrecisionError, PrecisionConfig,
                    PrecisionError, PrecisionPlan, SizeLimitError, SplitConflictError, SplitResult)

__all__ = ["adapt_precision", "split_ising", "PrecisionConfig", "PrecisionPlan", "SplitResult",
           "PrecisionError", "SizeLimitError", "NoFeasiblePrecisionError",
           "MultiplierSearchLimitError", "SplitConflictError"]
__version__ = "0.2.2"
