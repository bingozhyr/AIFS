"""Tag wheels for the bundled CPython 3.11 Linux x86-64 native runtime."""
import platform
import sys
from setuptools import Distribution, setup


if (sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 11)
        or sys.platform != "linux" or platform.machine() != "x86_64"):
    raise RuntimeError("This binary distribution requires CPython 3.11 on Linux x86-64")


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(distclass=BinaryDistribution)
