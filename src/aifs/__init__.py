"""AIFS GLM public API with lazy imports for optional backends."""

from .config import AIFSConfig, ContinuousConfig, RuntimeConfig, SAConfig, SplitConfig, CIMConfig
from .estimator import AIFS

__all__ = ["AIFS", "AIFSConfig", "ContinuousConfig", "RuntimeConfig", "SAConfig", "SplitConfig", "CIMConfig"]
__version__ = "1.5.11"
