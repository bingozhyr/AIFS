"""Local selector adapter of Lu et al.'s ReconST method (NAR 2026).

Paper: Optimal Gene Panel Selection for Targeted Spatial Transcriptomics Experiments.
https://doi.org/10.1093/nar/gkag621
Upstream code: https://github.com/haoranlustat/ReconST
The shared architecture and evaluation rules are local benchmark adaptations.
See THIRD_PARTY_NOTICES.txt for provenance and upstream license status.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .base import BaseFeatureSelectionPlugin, FeatureSelectionOutput, ParameterGroupSpec


class ReconSTFeatureSelection(BaseFeatureSelectionPlugin):
    """ReconST input gate decoupled from the autoencoder architecture.

    The original ReconST model multiplies each feature by a learnable
    ``feature_importance`` vector and applies an L1 penalty to that vector.
    This plugin keeps exactly that selection mechanism while leaving the
    encoder/decoder or predictor to the wrapper.
    """

    method_name = "ReconST"

    def __init__(
        self,
        num_features: int,
        *,
        init_value: float = 1.0,
        l1_lambda: float = 0.0,
        nonnegative: bool = False,
        hard_threshold: float = 0.001,
    ) -> None:
        super().__init__(num_features)
        if l1_lambda < 0:
            raise ValueError("l1_lambda must be non-negative")
        self.l1_lambda = float(l1_lambda)
        self.nonnegative = bool(nonnegative)
        self.hard_threshold = float(hard_threshold)
        self.feature_importance = nn.Parameter(torch.full((num_features,), float(init_value)))

    def raw_importance(self) -> Tensor:
        if self.nonnegative:
            return torch.relu(self.feature_importance)
        return self.feature_importance

    def scores(self) -> Tensor:
        return self.raw_importance().abs()

    def select(self, x: Tensor, *, training: bool | None = None) -> FeatureSelectionOutput:
        active_training = self.training if training is None else bool(training)
        weights = self.raw_importance()
        if not active_training and self.eval_mode == "hard":
            scores = weights.abs()
            weights = torch.where(scores >= self.hard_threshold, weights, torch.zeros_like(weights))
        return FeatureSelectionOutput(
            x=x * weights.to(device=x.device, dtype=x.dtype).unsqueeze(0),
            mask=weights,
        )

    def regularization_loss(self) -> Tensor:
        return self.feature_importance.new_tensor(self.l1_lambda) * self.raw_importance().abs().sum()

    def parameter_groups(
        self,
        *,
        plugin_lr: float | None = None,
        plugin_weight_decay: float | None = None,
        gate_lr: float | None = None,
    ) -> list[ParameterGroupSpec]:
        return [
            ParameterGroupSpec(
                name="reconst_feature_importance",
                params=[self.feature_importance],
                lr=gate_lr if gate_lr is not None else plugin_lr,
                weight_decay=plugin_weight_decay,
            )
        ]
