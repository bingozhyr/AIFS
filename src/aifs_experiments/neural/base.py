"""Base interfaces for plug-in feature-selection modules.

Feature selectors share the downstream autoencoder. A plugin transforms ``x`` and exposes any
extra training losses or update hooks it needs; the wrapper owns the downstream
network and composes the two modules.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor, nn


@dataclass
class FeatureSelectionOutput:
    """Output returned by a feature-selection plugin."""

    x: Tensor
    mask: Tensor | None = None




@dataclass
class ParameterGroupSpec:
    """Optimizer parameter group description.

    ``lr`` and ``weight_decay`` are optional so that callers can combine plugin
    groups with their own optimizer defaults.  This is the hook that allows
    learnable gates/QUBO parameters/replacement values to use learning rates
    independent of the downstream network.
    """

    name: str
    params: list[nn.Parameter]
    lr: float | None = None
    weight_decay: float | None = None

    def as_optimizer_group(self) -> dict[str, Any]:
        group: dict[str, Any] = {"params": self.params, "name": self.name}
        if self.lr is not None:
            group["lr"] = float(self.lr)
        if self.weight_decay is not None:
            group["weight_decay"] = float(self.weight_decay)
        return group


class BaseFeatureSelectionPlugin(nn.Module, ABC):
    """Common contract for all feature-selection plugins."""

    method_name: str = "base"

    def __init__(self, num_features: int) -> None:
        super().__init__()
        if num_features <= 0:
            raise ValueError("num_features must be positive")
        self.num_features = int(num_features)
        self.eval_mode = "soft"
        self.hard_threshold = 0.5

    @abstractmethod
    def select(self, x: Tensor, *, training: bool | None = None) -> FeatureSelectionOutput:
        """Transform input features before they are passed to a downstream net."""

    def forward(self, x: Tensor) -> Tensor:
        return self.select(x, training=self.training).x

    @abstractmethod
    def scores(self) -> Tensor:
        """Return one feature-importance score per input feature."""

    def hard_mask(self, threshold: float = 0.5, top_k: int | None = None) -> Tensor:
        scores = self.scores()
        if top_k is not None:
            if not 0 <= top_k <= self.num_features:
                raise ValueError("top_k must be between 0 and num_features")
            mask = torch.zeros_like(scores)
            if top_k > 0:
                mask[torch.topk(scores, k=top_k).indices] = 1.0
            return mask
        return (scores >= threshold).to(dtype=scores.dtype)

    def regularization_loss(self) -> Tensor:
        """Differentiable plugin penalty added to task loss by the wrapper."""

        return torch.zeros((), device=next(self.parameters(), torch.zeros(())).device)

    @contextmanager
    def use_eval_mode(self, mode: str, *, hard_threshold: float | None = None) -> Iterator[None]:
        """Temporarily switch deterministic evaluation behavior.

        Training-time stochastic/soft behavior is unchanged; plugins inspect
        this mode only when ``select(..., training=False)`` is used.
        """

        if mode not in {"soft", "hard"}:
            raise ValueError("mode must be 'soft' or 'hard'")
        old_mode = self.eval_mode
        old_threshold = self.hard_threshold
        self.eval_mode = mode
        if hard_threshold is not None:
            self.hard_threshold = float(hard_threshold)
        try:
            yield
        finally:
            self.eval_mode = old_mode
            self.hard_threshold = old_threshold


    @torch.no_grad()
    def after_optimizer_step(self) -> None:
        """Optional hook after one successful optimizer update."""

    def parameter_groups(
        self,
        *,
        plugin_lr: float | None = None,
        plugin_weight_decay: float | None = None,
    ) -> list[ParameterGroupSpec]:
        params = [p for p in self.parameters() if p.requires_grad]
        if not params:
            return []
        return [
            ParameterGroupSpec(
                name=self.method_name,
                params=params,
                lr=plugin_lr,
                weight_decay=plugin_weight_decay,
            )
        ]



def apply_mask_with_replacement(x: Tensor, mask: Tensor, replacement: Tensor | None = None) -> Tensor:
    """Apply a 1D feature mask, optionally filling dropped features."""

    if x.ndim != 2:
        raise ValueError("x must have shape (batch_size, num_features)")
    if mask.ndim != 1 or mask.numel() != x.size(1):
        raise ValueError("mask must have shape (num_features,)")
    mask_row = mask.to(device=x.device, dtype=x.dtype).unsqueeze(0)
    if replacement is None:
        return x * mask_row
    repl = replacement.to(device=x.device, dtype=x.dtype).unsqueeze(0)
    return x * mask_row + repl * (1.0 - mask_row)


def normal_cdf(x: Tensor) -> Tensor:
    return 0.5 * (1.0 + torch.erf(x / 2.0**0.5))
