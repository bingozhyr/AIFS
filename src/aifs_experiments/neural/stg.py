"""Local adapter of Yamada et al.'s stochastic gates (ICML 2020).

Paper: https://proceedings.mlr.press/v119/yamada20a.html
Upstream code: https://github.com/runopti/stg
The selector uses this benchmark's shared autoencoder and training loop.
See THIRD_PARTY_NOTICES.txt for local sampling and evaluation conventions.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .base import (
    BaseFeatureSelectionPlugin,
    FeatureSelectionOutput,
    ParameterGroupSpec,
    normal_cdf,
)


class STGFeatureSelection(BaseFeatureSelectionPlugin):
    """Stochastic Gates (STG) as a downstream-network-agnostic plugin."""

    method_name = "STG"

    def __init__(
        self,
        num_features: int,
        *,
        sigma: float = 0.5,
        gate_init: float = 0.5,
        penalty: float = 0.0,
        hard_threshold: float = 0.5,
    ) -> None:
        super().__init__(num_features)
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if penalty < 0:
            raise ValueError("penalty must be non-negative")
        self.sigma = float(sigma)
        self.penalty = float(penalty)
        self.hard_threshold = float(hard_threshold)
        self.mu = nn.Parameter(torch.full((num_features,), float(gate_init)))

    def scores(self) -> Tensor:
        return normal_cdf(self.mu / self.sigma).clamp(0.0, 1.0)

    def sample_gates(self, batch_size: int) -> Tensor:
        eps = torch.randn(batch_size, self.num_features, device=self.mu.device)
        return (self.mu.unsqueeze(0) + self.sigma * eps).clamp(0.0, 1.0)

    def select(self, x: Tensor, *, training: bool | None = None) -> FeatureSelectionOutput:
        active_training = self.training if training is None else bool(training)
        if active_training:
            gates = self.sample_gates(x.size(0))
            selected_x = x * gates.to(dtype=x.dtype)
            mask = gates
        else:
            scores = self.scores()
            if self.eval_mode == "hard":
                mask = (scores > self.hard_threshold).to(dtype=scores.dtype)
            else:
                mask = scores
            selected_x = x * mask.to(device=x.device, dtype=x.dtype).unsqueeze(0)
        return FeatureSelectionOutput(x=selected_x, mask=mask)

    def regularization_loss(self) -> Tensor:
        return self.mu.new_tensor(self.penalty) * self.scores().sum()

    def parameter_groups(
        self,
        *,
        plugin_lr: float | None = None,
        plugin_weight_decay: float | None = None,
        gate_lr: float | None = None,
    ) -> list[ParameterGroupSpec]:
        _ = plugin_weight_decay
        return [
            ParameterGroupSpec(
                name="stg_gate",
                params=[self.mu],
                lr=gate_lr if gate_lr is not None else plugin_lr,
                weight_decay=0.0,
            )
        ]
