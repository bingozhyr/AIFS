"""Alternating Ising Feature Selection (AIFS) plugin.

AIFS keeps a hard global support vector and updates it with a local QUBO
surrogate.  The plugin itself is downstream-network agnostic: a trainer builds
an objective closure that maps a differentiable mask ``z`` to task loss, and
the plugin turns that local objective into a QUBO.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn

from .base import (
    BaseFeatureSelectionPlugin,
    FeatureSelectionOutput,
    ParameterGroupSpec,
    apply_mask_with_replacement,
)
from .aifs_solver import QUBOSolverConfig, solve_torch_qubo

ObjectiveClosure = Callable[[Tensor], Tensor]


@dataclass
class QUBOTerms:
    linear: Tensor
    quadratic: Tensor
    base_loss: float


@dataclass
class QUBOSolution:
    mask: Tensor
    energy: float
    changed: int
    seed: int | None = None
    raw_energy: float | None = None


class AIFSFeatureSelection(BaseFeatureSelectionPlugin):
    """Hard-mask neural QUBO feature-selection plugin."""

    method_name = "AIFS"

    def __init__(
        self,
        num_features: int,
        *,
        cardinality_penalty: float = 0.0,
        target_k: int | None = None,
        qubo_ema_decay: float | None = None,
        hessian_chunk_size: int = 64,
        curvature: str = "full",
    ) -> None:
        super().__init__(num_features)
        if curvature not in {"full", "diagonal", "first_order"}:
            raise ValueError("Unknown curvature mode")
        self.curvature = curvature
        if cardinality_penalty < 0:
            raise ValueError("cardinality_penalty must be non-negative")
        if target_k is not None and not 0 <= target_k <= num_features:
            raise ValueError("target_k must be between 0 and num_features")
        if qubo_ema_decay is not None and not 0.0 <= qubo_ema_decay < 1.0:
            raise ValueError("qubo_ema_decay must be in [0, 1)")
        if hessian_chunk_size < 1:
            raise ValueError("hessian_chunk_size must be positive")

        self.register_buffer("support_mask", torch.ones(num_features))
        self.cardinality_penalty = float(cardinality_penalty)
        self.target_k = target_k
        self.replacement = nn.Parameter(torch.zeros(num_features))
        self.qubo_ema_decay = qubo_ema_decay
        self.hessian_chunk_size = int(hessian_chunk_size)
        self.register_buffer("_linear_ema", torch.zeros(num_features))
        self.register_buffer("_quadratic_ema", torch.zeros(num_features, num_features))
        self.register_buffer("_ema_initialized", torch.zeros((), dtype=torch.bool))

    def scores(self) -> Tensor:
        return self.support_mask.float()

    def hard_mask(self, threshold: float = 0.5, top_k: int | None = None) -> Tensor:
        _ = threshold, top_k
        return self.support_mask.float()

    def select(self, x: Tensor, *, training: bool | None = None) -> FeatureSelectionOutput:
        _ = training
        selected_x = apply_mask_with_replacement(x, self.support_mask, self.replacement)
        return FeatureSelectionOutput(
            x=selected_x,
            mask=self.support_mask,
        )

    def apply_mask(self, x: Tensor, mask: Tensor) -> Tensor:
        """Apply an arbitrary, possibly differentiable, feature mask."""

        return apply_mask_with_replacement(x, mask, self.replacement)

    @torch.no_grad()
    def set_support(self, mask: Tensor) -> None:
        if mask.ndim != 1 or mask.numel() != self.num_features:
            raise ValueError("mask must have shape (num_features,)")
        self.support_mask.copy_((mask.to(device=self.support_mask.device) > 0.5).float())

    def build_qubo_terms(self, objective: ObjectiveClosure) -> QUBOTerms:
        """Build exact second-order QUBO terms around the current support.

        ``objective`` must accept a differentiable mask ``z`` and return a
        scalar task loss. Autograd computes the mask gradient and Hessian;
        ``curvature`` selects full, diagonal, or first-order loss terms.
        """

        z0 = self.support_mask.detach().clone().requires_grad_(True)
        base = objective(z0)
        if base.ndim != 0:
            raise ValueError("objective must return a scalar tensor")
        grad = torch.autograd.grad(base, z0, create_graph=True)[0]
        hessian = (torch.zeros(self.num_features, self.num_features, device=z0.device,
                               dtype=z0.dtype) if self.curvature == "first_order"
                   else self._exact_hessian(grad, z0))
        if self.curvature == "diagonal":
            hessian = torch.diag(torch.diagonal(hessian))
        hessian = 0.5 * (hessian + hessian.T)
        linear = grad.detach()
        quadratic = hessian.detach()
        if self.qubo_ema_decay is not None:
            linear, quadratic = self._apply_ema(linear, quadratic)
        current = self.support_mask.to(device=linear.device, dtype=linear.dtype)
        linear = linear - quadratic @ current
        linear, quadratic = _fold_diagonal_into_linear(linear, quadratic)
        linear, quadratic = self._add_selection_penalty(linear, quadratic)
        return QUBOTerms(linear=linear, quadratic=quadratic, base_loss=float(base.detach()))

    def _exact_hessian(self, grad: Tensor, z0: Tensor) -> Tensor:
        """Compute exact Hessian rows in chunks using batched vector-Jacobian products."""

        rows: list[Tensor] = []
        for start in range(0, self.num_features, self.hessian_chunk_size):
            stop = min(start + self.hessian_chunk_size, self.num_features)
            chunk_size = stop - start
            grad_outputs = torch.zeros(
                (chunk_size, self.num_features),
                device=grad.device,
                dtype=grad.dtype,
            )
            local_indices = torch.arange(chunk_size, device=grad.device)
            grad_outputs[local_indices, start + local_indices] = 1.0
            rows.append(
                torch.autograd.grad(
                    grad,
                    z0,
                    grad_outputs=grad_outputs,
                    retain_graph=stop < self.num_features,
                    is_grads_batched=True,
                )[0]
            )
        return torch.cat(rows, dim=0)

    def _add_selection_penalty(self, linear: Tensor, quadratic: Tensor) -> tuple[Tensor, Tensor]:
        linear = linear.clone()
        quadratic = quadratic.clone()
        if self.cardinality_penalty > 0:
            if self.target_k is None:
                raise ValueError("target_k must be set for cardinality penalty")
            # lambda * (sum(s) - k)^2
            lam = self.cardinality_penalty
            linear = linear + lam * (1.0 - 2.0 * float(self.target_k))
            cardinality_quadratic = 2.0 * lam * torch.ones_like(quadratic)
            cardinality_quadratic.fill_diagonal_(0.0)
            quadratic = quadratic + cardinality_quadratic
        quadratic = 0.5 * (quadratic + quadratic.T)
        quadratic.fill_diagonal_(0.0)
        return linear, quadratic

    def _apply_ema(self, linear: Tensor, quadratic: Tensor) -> tuple[Tensor, Tensor]:
        decay = float(self.qubo_ema_decay)
        if not bool(self._ema_initialized.item()):
            self._linear_ema.copy_(linear.detach())
            self._quadratic_ema.copy_(quadratic.detach())
            self._ema_initialized.fill_(True)
        else:
            self._linear_ema.mul_(decay).add_(linear.detach(), alpha=1.0 - decay)
            self._quadratic_ema.mul_(decay).add_(quadratic.detach(), alpha=1.0 - decay)
        return self._linear_ema.clone(), self._quadratic_ema.clone()

    def solve_qubo(
        self,
        terms: QUBOTerms,
        *,
        max_support_changes: int | None = None,
        solver_config: QUBOSolverConfig | None = None,
        seed: int | None = None,
    ) -> QUBOSolution:
        """Solve the dense QUBO and apply the task-level support-change cap."""
        if solver_config is None:
            solver_config = QUBOSolverConfig()

        raw_mask = solve_torch_qubo(
            linear=terms.linear,
            quadratic=terms.quadratic,
            initial_mask=self.support_mask,
            config=solver_config,
            seed=seed,
        )
        raw_energy = float(_qubo_energy(raw_mask, terms.linear, terms.quadratic))
        mask = raw_mask
        effective_max_support_changes = max_support_changes
        if effective_max_support_changes is not None:
            mask = _limit_support_changes(
                current=self.support_mask.to(device=mask.device, dtype=mask.dtype),
                proposed=mask,
                terms=terms,
                max_changes=effective_max_support_changes,
            )
        changed = int((mask.cpu() != self.support_mask.cpu()).sum().item())
        energy = float(_qubo_energy(mask, terms.linear, terms.quadratic))
        return QUBOSolution(
            mask=mask.detach(),
            energy=energy,
            changed=changed,
            seed=seed,
            raw_energy=raw_energy,
        )

    def apply_solution(self, solution: QUBOSolution) -> None:
        self.set_support(solution.mask)

    def parameter_groups(
        self,
        *,
        plugin_lr: float | None = None,
        plugin_weight_decay: float | None = None,
        replacement_lr: float | None = None,
    ) -> list[ParameterGroupSpec]:
        return [
            ParameterGroupSpec(
                name="aifs_replacement",
                params=[self.replacement],
                lr=replacement_lr if replacement_lr is not None else plugin_lr,
                weight_decay=plugin_weight_decay,
            )
        ]



def _qubo_energy(mask: Tensor, linear: Tensor, quadratic: Tensor) -> Tensor:
    mask = mask.to(device=linear.device, dtype=linear.dtype)
    return 0.5 * mask @ quadratic @ mask + linear @ mask


def _fold_diagonal_into_linear(linear: Tensor, quadratic: Tensor) -> tuple[Tensor, Tensor]:
    """Convert dense ``0.5 s^T Q s + c^T s`` terms to diagonal-free BQM terms."""

    quadratic = 0.5 * (quadratic + quadratic.T)
    linear = linear + 0.5 * torch.diag(quadratic)
    quadratic = quadratic.clone()
    quadratic.fill_diagonal_(0.0)
    return linear, quadratic


def _limit_support_changes(
    *,
    current: Tensor,
    proposed: Tensor,
    terms: QUBOTerms,
    max_changes: int,
) -> Tensor:
    if max_changes < 0:
        raise ValueError("max_changes must be non-negative")
    diff = torch.where(current != proposed)[0]
    if diff.numel() <= max_changes:
        return proposed
    accepted = current.clone()
    remaining = diff.clone()
    quadratic = 0.5 * (terms.quadratic + terms.quadratic.T)
    linear = terms.linear
    for _ in range(max_changes):
        if remaining.numel() == 0:
            break
        direction = proposed[remaining] - accepted[remaining]
        q_s = quadratic @ accepted
        deltas = direction * (linear[remaining] + q_s[remaining])
        deltas = deltas + 0.5 * direction.pow(2) * quadratic.diag()[remaining]
        best_delta, best_pos = deltas.min(dim=0)
        if float(best_delta) >= 0.0:
            break
        best_idx = remaining[int(best_pos.item())]
        accepted[best_idx] = proposed[best_idx]
        keep = torch.ones(remaining.numel(), device=remaining.device, dtype=torch.bool)
        keep[int(best_pos.item())] = False
        remaining = remaining[keep]
    return accepted
