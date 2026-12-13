"""Small array adapter; high-cost math stays in NumPy or on the Torch device."""

import numpy as np


class Arrays:
    def __init__(self, runtime):
        runtime = runtime.resolved()
        self.device = runtime.device
        self.torch = None
        if runtime.numerical_backend == "torch":
            import torch

            self.torch = torch
            if self.device.startswith("cuda:") and not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but is unavailable")
            self.dtype = getattr(torch, runtime.dtype)
        else:
            self.dtype = np.float64

    def array(self, value, integer=False):
        if self.torch:
            return self.torch.as_tensor(
                value, dtype=self.torch.int64 if integer else self.dtype, device=self.device
            )
        return np.asarray(value, dtype=np.int64 if integer else self.dtype)

    def numpy(self, value):
        if self.torch and isinstance(value, self.torch.Tensor):
            return value.detach().cpu().numpy().copy()
        return np.array(value, copy=True)

    def copy(self, value):
        return value.clone() if self.torch else value.copy()

    def zeros(self, shape):
        return (
            self.torch.zeros(shape, dtype=self.dtype, device=self.device)
            if self.torch
            else np.zeros(shape)
        )

    def ones(self, shape):
        return self.zeros(shape) + 1.0

    def eye(self, n):
        return self.torch.eye(n, dtype=self.dtype, device=self.device) if self.torch else np.eye(n)

    def diag(self, a):
        return self.torch.diag(a) if self.torch else np.diag(a)

    def sum(self, a, axis=None):
        return a.sum() if axis is None else a.sum(axis=axis)

    def mean(self, a, axis=None):
        return a.mean() if axis is None else a.mean(axis=axis)

    def norm_rows(self, a):
        return self.torch.linalg.vector_norm(a, dim=1) if self.torch else np.linalg.norm(a, axis=1)

    def indices(self, condition):
        return (
            self.torch.nonzero(condition, as_tuple=True)[0]
            if self.torch
            else np.flatnonzero(condition)
        )

    def arange(self, n):
        return self.torch.arange(n, device=self.device) if self.torch else np.arange(n)

    def argmin(self, a):
        return int(a.argmin())

    def argsort(self, a):
        return self.torch.argsort(a, stable=True) if self.torch else np.argsort(a, kind="stable")

    def finite(self, a):
        return bool(self.torch.isfinite(a).all()) if self.torch else bool(np.isfinite(a).all())

    def softmax(self, logits):
        if self.torch:
            return self.torch.softmax(logits, dim=1)
        from scipy.special import softmax

        return softmax(logits, axis=1)
