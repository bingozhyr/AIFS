"""Record source hashes, dependency versions, device and solver configuration."""

import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
from .config import QUANTIZED_BACKENDS


def source_fingerprint():
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def runtime_report(config):
    from . import __version__

    config = config.resolved()
    names = ["numpy", "scipy", "scikit-learn", "threadpoolctl"]
    if config.runtime.numerical_backend == "torch" or config.sa.backend in QUANTIZED_BACKENDS:
        names.append("torch")
    if config.sa.backend in ("kaiwu", "kaiwu_split_fast_sa", "kaiwu_cim"):
        names.append("kaiwu")
    if config.sa.backend in QUANTIZED_BACKENDS:
        names.append("precision-split")
    packages = {"aifs-paper": __version__}
    for name in names:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    bundled_runtime = False
    if "kaiwu" in names:
        import kaiwu

        packages["kaiwu"] = kaiwu.__version__
        bundled_runtime = getattr(kaiwu, "__aifs_bundled__", False)
    if "precision-split" in names:
        import precision_split

        packages["precision-split"] = precision_split.__version__
    result = dict(
        python=platform.python_version(), packages=packages, source_sha256=source_fingerprint(),
        device=config.runtime.device, numerical_backend=config.runtime.numerical_backend,
        solver_backend=config.sa.backend,
        bundled_kaiwu=bundled_runtime,
        precision_planner=config.sa.precision.planning_backend
        if config.sa.backend in QUANTIZED_BACKENDS else None,
    )
    if config.runtime.device.startswith("cuda:"):
        import torch

        result.update(
            cuda=torch.version.cuda,
            gpu_name=torch.cuda.get_device_name(config.runtime.device),
            gpu_total_mib=torch.cuda.get_device_properties(config.runtime.device).total_memory
            / 2**20,
        )
    return result
