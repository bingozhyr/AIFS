"""Common utilities required by the packaged SA and CIM clients."""

from kaiwu.common._logger import logger
from kaiwu.common._solution_pool import HeapUniquePool

__all__ = ["logger", "HeapUniquePool", "CheckpointManager"]


def __getattr__(name):
    if name == "CheckpointManager":
        from kaiwu.common._checkpoint import CheckpointManager
        return CheckpointManager
    raise AttributeError(name)
