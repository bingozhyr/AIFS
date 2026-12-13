"""Explicit algorithm/numerical/runtime contracts with strict JSON loading."""

from dataclasses import asdict, dataclass, field, replace
import math
import re


QUANTIZED_BACKENDS = ("split_sa", "cim", "kaiwu_split_fast_sa", "kaiwu_cim")


def validate_device(device):
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda:[0-9]+", device):
        raise ValueError("device must be cpu or explicit cuda:N")
    return device


def resolve_solver_backend(backend, device):
    """All annealing uses Kaiwu FastSA, independently of model device."""
    validate_device(device)
    if backend in ("sa", "kaiwu"):
        return "kaiwu"
    if backend in ("split_sa", "kaiwu_split_fast_sa"):
        return "kaiwu_split_fast_sa"
    if backend in ("cim", "kaiwu_cim"):
        return "kaiwu_cim"
    if backend == "exact":
        return backend
    raise ValueError("Unknown SA backend; use sa, split_sa or cim (exact is test-only)")


def split_planner(device):
    validate_device(device)
    return "cpu"


def positive_int(name, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def nonnegative(name, value):
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class ContinuousConfig:
    max_iter: int | None = None
    tolerance: float = 1e-4
    change_tolerance: float = 1e-12
    history_size: int = 100


@dataclass(frozen=True)
class SplitConfig:
    target_precision: int = 14
    max_size: int = 1001
    start_precision: int | None = None
    max_precision: int = 32
    search_mode: str = "max_feasible"
    precision_step: int = 4
    block_rows: int = 256
    max_matrix_bytes: int = 512 * 1024**2
    max_multiplier_trials: int | None = 4096
    conflict_policy: str = "vote"
    # Serialized explicitly so finite-precision runs record their CPU planner.
    planning_backend: str = "auto"
    quantization_mode: str = "round"

    def validate(self):
        if self.quantization_mode not in ("standard", "round"):
            raise ValueError("precision.quantization_mode must be standard or round")
        if self.planning_backend not in ("auto", "cpu"):
            raise ValueError("precision.planning_backend must be auto or cpu")
        for name in ("target_precision", "max_precision", "start_precision"):
            value = getattr(self, name)
            if name == "start_precision" and value is None:
                continue
            positive_int(f"precision.{name}", value, minimum=2)
            if value > 32:
                raise ValueError(f"precision.{name} must be <= 32")
        lower = self.target_precision if self.start_precision is None else self.start_precision
        if lower > self.max_precision:
            raise ValueError("precision.max_precision must be >= start_precision")
        for name in ("max_size", "precision_step", "block_rows", "max_matrix_bytes"):
            positive_int(f"precision.{name}", getattr(self, name))
        if self.max_multiplier_trials is not None:
            positive_int("precision.max_multiplier_trials", self.max_multiplier_trials)
        if self.search_mode not in ("max_feasible", "legacy"):
            raise ValueError("precision.search_mode must be max_feasible or legacy")
        if self.conflict_policy not in ("vote", "error"):
            raise ValueError("precision.conflict_policy must be vote or error")
        return self

    def precision_config(self, device="cpu"):
        from precision_split import PrecisionConfig

        values = asdict(self)
        values.pop("conflict_policy")
        values["planning_backend"] = split_planner(device)
        return PrecisionConfig(**values)


@dataclass(frozen=True)
class CIMConfig:
    project_no: str | None = None
    task_mode: str = "sample"
    task_name_prefix: str = "aifs"
    save_dir: str | None = None
    cleanup_records: bool = True
    interval: int = 5
    priority: int = 0
    sample_sort_mode: int = 1
    request_timeout: float | None = None
    retry_network_errors: bool = True


@dataclass(frozen=True)
class SAConfig:
    backend: str = "sa"
    reads: int = 32
    temperatures: int = 200
    sweeps_per_temperature: int = 1
    seed: int = 0
    process_num: int = 1
    thread_num: int = 1
    precision: SplitConfig = field(default_factory=SplitConfig)
    cim: CIMConfig = field(default_factory=CIMConfig)


@dataclass(frozen=True)
class RuntimeConfig:
    numerical_backend: str = "auto"
    device: str = "cpu"
    dtype: str = "float64"
    cpu_threads: int = 1
    curvature_chunk_rows: int | None = None

    def resolved(self):
        validate_device(self.device)
        if self.numerical_backend not in ("auto", "numpy", "torch"):
            raise ValueError("Unknown numerical backend")
        backend = self.numerical_backend
        if self.device.startswith("cuda:"):
            backend = "torch"
        elif backend == "auto":
            backend = "numpy"
        return replace(self, numerical_backend=backend)


@dataclass(frozen=True)
class AIFSConfig:
    task: str = "regression"
    curvature: str = "full"
    selection: str = "penalty"
    penalty: float = 0.01
    target_k: int | None = None
    cardinality_strength: float = 0.01
    ridge_alpha: float = 1e-5
    ridge_scaling: str = "per_sample"
    patience: int = 32
    tolerance: float = 1e-6
    max_iter: int | None = None
    max_support_changes: int | None = None
    max_support_change_ratio: float | None = None
    trust_region_penalty: float = 0.0
    continuous: ContinuousConfig = field(default_factory=ContinuousConfig)
    sa: SAConfig = field(default_factory=SAConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def resolved(self):
        runtime = self.runtime.resolved()
        self.sa.precision.validate()
        sa = replace(self.sa,
                     backend=resolve_solver_backend(self.sa.backend, runtime.device),
                     precision=replace(self.sa.precision,
                                       planning_backend=split_planner(runtime.device)))
        return replace(self, runtime=runtime, sa=sa)

    def validate(self, n_features=None):
        r = self.runtime.resolved()
        backend = resolve_solver_backend(self.sa.backend, r.device)
        if self.task not in ("regression", "classification"):
            raise ValueError("task must be regression or classification")
        if self.curvature not in ("full", "diagonal", "first_order"):
            raise ValueError("Unknown loss curvature")
        if self.selection not in ("penalty", "card"):
            raise ValueError("selection must be penalty or card")
        if self.selection == "card":
            positive_int("target_k", self.target_k)
            if n_features is not None and self.target_k > n_features:
                raise ValueError("target_k exceeds candidate count")
        for name in (
            "penalty",
            "cardinality_strength",
            "ridge_alpha",
            "tolerance",
            "trust_region_penalty",
        ):
            nonnegative(name, getattr(self, name))
        if self.ridge_scaling not in ("per_sample", "absolute"):
            raise ValueError("ridge_scaling must be per_sample or absolute")
        positive_int("patience", self.patience)
        for name in ("max_iter", "max_support_changes"):
            if getattr(self, name) is not None:
                positive_int(name, getattr(self, name), minimum=0)
        if self.max_support_change_ratio is not None:
            nonnegative("max_support_change_ratio", self.max_support_change_ratio)
        if self.continuous.max_iter is not None:
            positive_int("continuous.max_iter", self.continuous.max_iter)
        positive_int("continuous.history_size", self.continuous.history_size)
        for name in ("tolerance", "change_tolerance"):
            nonnegative(f"continuous.{name}", getattr(self.continuous, name))
        for name in (
            "reads",
            "temperatures",
            "sweeps_per_temperature",
            "process_num",
            "thread_num",
        ):
            positive_int(f"sa.{name}", getattr(self.sa, name))
        positive_int("sa.seed", self.sa.seed, minimum=0)
        if backend in QUANTIZED_BACKENDS:
            self.sa.precision.validate()
            if n_features is not None and n_features + 1 > self.sa.precision.max_size:
                raise ValueError("precision.max_size must include the auxiliary Ising spin")
        if backend == "kaiwu_cim":
            cim = self.sa.cim
            if cim.task_mode not in ("sample", "quota"):
                raise ValueError("cim.task_mode must be sample or quota")
            if not cim.save_dir:
                raise ValueError("cim.save_dir must be an explicit cache directory")
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", cim.task_name_prefix):
                raise ValueError("cim.task_name_prefix must be 1-80 safe ASCII characters")
            positive_int("cim.interval", cim.interval)
            positive_int("cim.priority", cim.priority, minimum=0)
            if cim.sample_sort_mode not in (1, 2, 3, 4):
                raise ValueError("cim.sample_sort_mode must be 1, 2, 3 or 4")
            if cim.task_mode == "sample" and not 10 <= self.sa.reads <= 2000:
                raise ValueError("CIM sampling mode requires 10-2000 reads")
            if cim.request_timeout is not None:
                nonnegative("cim.request_timeout", cim.request_timeout)
                if cim.request_timeout == 0:
                    raise ValueError("cim.request_timeout must be positive or None")
            for name in ("cleanup_records", "retry_network_errors"):
                if not isinstance(getattr(cim, name), bool):
                    raise ValueError(f"cim.{name} must be boolean")
        if n_features is not None:
            limit = {"exact": 16}.get(backend)
            if limit is not None and n_features > limit:
                raise ValueError(f"{backend} supports at most {limit} variables")
        if r.numerical_backend not in ("numpy", "torch") or r.dtype not in ("float64", "float32"):
            raise ValueError("Unsupported numerical backend/dtype")
        if r.numerical_backend == "numpy" and (r.device != "cpu" or r.dtype != "float64"):
            raise ValueError("The reference NumPy backend uses CPU float64")
        positive_int("cpu_threads", r.cpu_threads)
        if self.sa.process_num * self.sa.thread_num > r.cpu_threads:
            raise ValueError("SA worker/thread budget exceeds cpu_threads")
        if r.curvature_chunk_rows is not None:
            positive_int("curvature_chunk_rows", r.curvature_chunk_rows)
        return self

    def effective_ridge(self, n):
        return self.ridge_alpha * (n if self.ridge_scaling == "per_sample" else 1)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        if "sa" in value:
            sa = dict(value["sa"])
            for key, constructor in [("precision", SplitConfig), ("cim", CIMConfig)]:
                if key in sa:
                    sa[key] = constructor(**sa[key])
            value["sa"] = sa
        for key, constructor in [
            ("continuous", ContinuousConfig),
            ("sa", SAConfig),
            ("runtime", RuntimeConfig),
        ]:
            if key in value:
                value[key] = constructor(**value[key])
        return cls(**value).validate()
