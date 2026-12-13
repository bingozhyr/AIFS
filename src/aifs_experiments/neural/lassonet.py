"""LassoNet skip connection and proximal update for the shared autoencoder.

Paper: Lemhadri et al. (2021), https://www.jmlr.org/papers/v22/20-848.html
Upstream proximal operator: https://github.com/lasso-net/lassonet
See THIRD_PARTY_NOTICES.txt for attribution.
"""
import torch
from torch import nn
from lassonet.prox import inplace_prox

from .base import BaseFeatureSelectionPlugin, FeatureSelectionOutput


class LassoNetFeatureSelection(BaseFeatureSelectionPlugin):
    method_name = "LassoNet"

    def __init__(self, num_features, *, output_dim):
        super().__init__(num_features)
        if output_dim <= 0:
            raise ValueError("output_dim must be positive")
        self.skip = nn.Linear(num_features, output_dim, bias=False)
        self.first_layer = None

    def scores(self):
        return torch.norm(self.skip.weight, p=2, dim=0)

    def hard_mask(self, threshold=0.5, top_k=None):
        with torch.no_grad():
            return (torch.norm(self.skip.weight.data, p=2, dim=0) != 0).to(self.skip.weight.dtype)

    def select(self, x, *, training=None):
        if x.ndim != 2 or x.size(1) != self.num_features:
            raise ValueError(f"x must have shape (batch_size, {self.num_features})")
        active_training = self.training if training is None else bool(training)
        mask = self.hard_mask().to(x)
        transformed = x if active_training or self.eval_mode == "soft" else x * mask.unsqueeze(0)
        return FeatureSelectionOutput(x=transformed, mask=mask)


class LassoNetModel(nn.Module):
    """Transfer the pretrained AE input layer into the constrained LassoNet branch."""

    def __init__(self, feature_selector, downstream):
        super().__init__()
        first = downstream.encoder[0]
        if not isinstance(first, nn.Linear) or first.in_features != feature_selector.num_features:
            raise ValueError("The autoencoder must start with a feature-aligned Linear layer")
        feature_selector.first_layer = first
        downstream.encoder[0] = nn.Identity()
        self.feature_selector = feature_selector
        self.downstream = downstream

    def forward(self, x):
        selected = self.feature_selector.select(x, training=self.training).x
        skip = self.feature_selector.skip(selected)
        nonlinear = self.downstream(self.feature_selector.first_layer(selected))
        if nonlinear.shape != skip.shape:
            raise ValueError("LassoNet skip and autoencoder outputs must have the same shape")
        return skip + nonlinear

    @torch.no_grad()
    def prox(self, *, lambda_, M):
        inplace_prox(beta=self.feature_selector.skip,
                     theta=self.feature_selector.first_layer,
                     lambda_=lambda_, lambda_bar=0.0, M=M)
