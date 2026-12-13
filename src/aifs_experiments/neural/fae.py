"""PyTorch adapter of Wu and Cheng's Fractal Autoencoders (AAAI 2021).

Ported from xinxingwu-uk/FAE, commit 7993cc46ab813fa06fd1d0b84418c5f47939c73c,
README Feature_Select_Layer and Example/FAE.ipynb.
Source: https://github.com/xinxingwu-uk/FAE
Paper: https://doi.org/10.1609/aaai.v35i12.17242
See licenses/fae.LICENSE and THIRD_PARTY_NOTICES.txt.
"""

from __future__ import annotations

import math
from numbers import Integral

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base import BaseFeatureSelectionPlugin, FeatureSelectionOutput, ParameterGroupSpec
from .wrapper import FeatureSelectionModelWrapper


class FractalAutoencoderFeatureSelection(BaseFeatureSelectionPlugin):
    """Nonnegative scores with the upstream kth-value thresholding rule.

    Boundary ties are retained, exactly as tf.where(kernel < kth, 0, kernel).
    Thus target_k is nominal: ties can retain more entries, while zeros can
    leave fewer than k effective inputs. The resulting support is used directly.
    """

    method_name = "FAE"

    def __init__(self, num_features: int, *, target_k: int, lambda2: float = 0.1):
        super().__init__(num_features)
        if isinstance(target_k, bool) or not isinstance(target_k, Integral) or not 1 <= target_k <= num_features:
            raise ValueError("target_k must be an integer in [1, num_features]")
        if not math.isfinite(lambda2) or lambda2 < 0:
            raise ValueError("lambda2 must be finite and nonnegative")
        self.target_k = int(target_k)
        self.lambda2 = float(lambda2)
        self.feature_importance = nn.Parameter(torch.empty(num_features))
        nn.init.uniform_(self.feature_importance, 0.999999, 0.9999999)

    def get_extra_state(self):
        return dict(version=1, target_k=self.target_k, lambda2=self.lambda2,
                    topk_rule="upstream_kth_value_inclusive", projection="post_step_nonnegative")

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("FAE checkpoint configuration mismatch")

    def scores(self) -> Tensor:
        return self.feature_importance

    def topk_weights(self, top_k: int | None = None) -> Tensor:
        k = self.target_k if top_k is None else top_k
        if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= self.num_features:
            raise ValueError("top_k must be an integer in [1, num_features]")
        weights = self.feature_importance
        kth = torch.topk(weights, k=k).values[-1]
        return torch.where(weights < kth, torch.zeros_like(weights), weights)

    def hard_mask(self, threshold: float = 0.5, top_k: int | None = None) -> Tensor:
        _ = threshold
        weights = self.topk_weights(top_k)
        return (weights != 0).to(weights.dtype)

    def _transform(self, x: Tensor, weights: Tensor) -> FeatureSelectionOutput:
        if x.ndim != 2 or x.shape[1] != self.num_features:
            raise ValueError("x must have shape (batch_size, num_features)")
        return FeatureSelectionOutput(
            x=x * weights.to(x).unsqueeze(0), mask=weights,
        )

    def select_topk(self, x: Tensor) -> FeatureSelectionOutput:
        return self._transform(x, self.topk_weights())

    def select(self, x: Tensor, *, training: bool | None = None) -> FeatureSelectionOutput:
        training = self.training if training is None else training
        if not training and self.eval_mode == "hard":
            return self.select_topk(x)
        return self._transform(x, self.feature_importance)

    def regularization_loss(self) -> Tensor:
        return self.lambda2 * self.feature_importance.abs().sum()

    @torch.no_grad()
    def after_optimizer_step(self) -> None:
        # Apply the upstream Keras NonNeg projection after each optimizer step.
        self.feature_importance.clamp_(min=0)

    def parameter_groups(self, *, plugin_lr=None, plugin_weight_decay=None):
        _ = plugin_weight_decay
        return [ParameterGroupSpec("fae_feature_importance", [self.feature_importance],
                                   lr=plugin_lr, weight_decay=0.0)]


class FractalAutoencoderModel(FeatureSelectionModelWrapper):
    """Two weighted reconstructions using ONE shared downstream AE."""

    def __init__(self, feature_selector: FractalAutoencoderFeatureSelection,
                 downstream: nn.Module, *, lambda1: float = 2.0):
        super().__init__(feature_selector, downstream)
        if not math.isfinite(lambda1) or lambda1 < 0:
            raise ValueError("lambda1 must be finite and nonnegative")
        self.lambda1 = float(lambda1)

    def get_extra_state(self):
        return dict(version=1, lambda1=self.lambda1, reduction="mean", shared_downstream=True)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("FAE model checkpoint configuration mismatch")

    def compute_loss(self, x: Tensor, target: Tensor, *, loss_fn=None, **kwargs):
        if kwargs:
            raise TypeError(f"unsupported FAE loss options: {sorted(kwargs)}")
        loss_fn = F.mse_loss if loss_fn is None else loss_fn
        selector = self.feature_selector
        global_selection = selector.select(x, training=True)
        topk_selection = selector.select_topk(x)
        global_pred = self.downstream(global_selection.x)
        topk_pred = self.downstream(topk_selection.x)
        global_loss = loss_fn(global_pred, target)
        topk_loss = loss_fn(topk_pred, target)
        penalty = selector.regularization_loss()
        plugin_loss = self.lambda1 * topk_loss
        total = global_loss + plugin_loss + penalty
        return total, dict(task_loss=global_loss.detach(), topk_task_loss=topk_loss.detach(),
                           regularization_loss=penalty.detach(), plugin_loss=plugin_loss.detach(),
                           total_loss=total.detach())
