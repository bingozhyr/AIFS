"""Configuration checks shared by training, plots and panel export."""
from . import GLM_METHODS

TASKS = ("cbmc", "pbmc", "pancreas", "liver", "retina")
NEURAL_METHODS = ("aifs", "fae", "stg", "reconst", "lassonet", "hvg")
CURVATURES = ("full", "diagonal", "first_order")


def validate_glm(*, task, method, backend="sa", curvature="full",
                 learning_rate=.01, precision_size=1001, fold=0):
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}")
    if method not in GLM_METHODS:
        raise ValueError(f"method must be one of {GLM_METHODS}")
    if fold not in range(5):
        raise ValueError("fold must be an integer from 0 through 4")
    if method == "mrmr" and task in {"cbmc", "pbmc"}:
        raise ValueError("mRMR requires a classification task")
    configurations = (("sa", "full"),)
    if method == "aifs_l0":
        configurations = tuple(("sa", mode) for mode in CURVATURES) + (("cim", "full"),)
    if (backend, curvature) not in configurations:
        raise ValueError(f"(backend, curvature) must be one of {configurations}")
    if precision_size != 1001:
        raise ValueError("GLM precision_size must be 1001")
    if method == "hc" and learning_rate != .01:
        raise ValueError("HC learning_rate must be 0.01")


def is_glm_result(row):
    try:
        validate_glm(**{k: row[k] for k in (
            "task", "method", "backend", "curvature", "learning_rate", "precision_size", "fold")
            if k in row})
    except (ValueError, TypeError):
        return False
    return True


def validate_neural(cfg):
    if cfg.method not in NEURAL_METHODS:
        raise ValueError(f"method must be one of {NEURAL_METHODS}")
    configurations = (("sa", "full"),)
    if cfg.method == "aifs":
        configurations = tuple(("sa", mode) for mode in CURVATURES) + (("split_sa", "full"),)
    if (cfg.backend, cfg.curvature) not in configurations:
        raise ValueError(f"(backend, curvature) must be one of {configurations}")
    if cfg.backend == "split_sa" and (
            cfg.quantization_mode != "standard" or cfg.precision_search != "legacy" or
            cfg.precision_size != 1123):
        raise ValueError("14-bit configuration requires standard scaling, legacy search and precision_size=1123")
