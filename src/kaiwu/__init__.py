"""Minimal binary Kaiwu API used by the AIFS reproduction package."""

import platform
import sys
from importlib import import_module

if (sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 11)
        or sys.platform != "linux" or platform.machine() != "x86_64"):
    raise ImportError("The bundled Kaiwu runtime requires CPython 3.11 on Linux x86-64")

__version__ = "1.1.0a0"
__aifs_bundled__ = True
__all__ = ["common", "core", "license", "classical", "cim"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = import_module(f"kaiwu.{name}")
    globals()[name] = module
    return module
