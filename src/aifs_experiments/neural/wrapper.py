"""Wrapper that composes a feature-selection plugin with any downstream net."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import Tensor, nn
from torch.nn import functional as F

from .base import BaseFeatureSelectionPlugin, ParameterGroupSpec

TaskLossFn = Callable[[Tensor, Tensor], Tensor]


class FeatureSelectionModelWrapper(nn.Module):
    """Compose ``feature_selector`` and ``downstream`` as a single model.

    The downstream module only sees transformed features.  It can be an MLP,
    autoencoder, transformer, graph model, or any other ``nn.Module`` that
    accepts the plugin output tensor.
    """

    def __init__(
        self,
        feature_selector: BaseFeatureSelectionPlugin,
        downstream: nn.Module,
    ) -> None:
        super().__init__()
        self.feature_selector = feature_selector
        self.downstream = downstream

    def forward(self, x: Tensor, **downstream_kwargs: Any) -> Tensor:
        selection = self.feature_selector.select(x, training=self.training)
        return self.downstream(selection.x, **downstream_kwargs)

    def compute_loss(
        self,
        x: Tensor,
        target: Tensor,
        *,
        loss_fn: TaskLossFn | None = None,
        **downstream_kwargs: Any,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        pred = self.forward(x, **downstream_kwargs)
        if loss_fn is None:
            task_loss = F.mse_loss(pred.squeeze(-1), target)
        else:
            task_loss = loss_fn(pred, target)
        regularization = self.feature_selector.regularization_loss()
        plugin_loss = task_loss.new_zeros(())
        total = task_loss + regularization + plugin_loss
        return total, {
            "task_loss": task_loss.detach(),
            "regularization_loss": regularization.detach(),
            "plugin_loss": plugin_loss.detach(),
            "total_loss": total.detach(),
        }

    def parameter_groups(
        self,
        *,
        downstream_lr: float | None = None,
        downstream_weight_decay: float | None = None,
        plugin_lr: float | None = None,
        plugin_weight_decay: float | None = None,
        plugin_group_kwargs: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        plugin_kwargs = dict(plugin_group_kwargs or {})
        groups = [
            spec.as_optimizer_group()
            for spec in self.feature_selector.parameter_groups(
                plugin_lr=plugin_lr,
                plugin_weight_decay=plugin_weight_decay,
                **plugin_kwargs,
            )
        ]
        downstream_params = [p for p in self.downstream.parameters() if p.requires_grad]
        if downstream_params:
            spec = ParameterGroupSpec(
                name="downstream",
                params=downstream_params,
                lr=downstream_lr,
                weight_decay=downstream_weight_decay,
            )
            groups.append(spec.as_optimizer_group())
        return groups
