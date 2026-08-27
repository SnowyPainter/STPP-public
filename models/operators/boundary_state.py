"""Boundary-weighted aggregation for EventFlow count prediction."""

from __future__ import annotations

from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


class BoundaryStateAggregation(nn.Module):
    """Aggregate event embeddings as a recency-weighted sum divided by root mass."""

    def __init__(self, initial_decay: float = 1.0, epsilon: float = 1e-6):
        super().__init__()
        inverse_softplus = torch.log(torch.expm1(torch.tensor(initial_decay)))
        self.log_decay = nn.Parameter(inverse_softplus)
        self.epsilon = float(epsilon)

    def forward(self, event_embedding: torch.Tensor, event_time: torch.Tensor,
                event_mask: torch.Tensor, boundary: torch.Tensor) -> torch.Tensor:
        mask = event_mask.bool()
        lag = (boundary[:, None] - event_time).clamp_min(0)
        decay = F.softplus(self.log_decay)
        weight = torch.exp(-decay * lag) * mask.to(event_embedding.dtype)
        mass = weight.sum(1).clamp_min(self.epsilon)
        weighted_sum = (event_embedding * weight[..., None]).sum(1)
        return weighted_sum / mass.sqrt()[:, None]


class ResidualBoundaryStateAggregation(nn.Module):
    """Add a learnable boundary-local correction to a global EventFlow state."""

    def __init__(self, initial_decay: float = 1.0):
        super().__init__()
        self.local = BoundaryStateAggregation(initial_decay=initial_decay)
        # An exact baseline at initialization lets validation decide whether
        # the extra recency path is useful instead of deleting the global path.
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, global_state: torch.Tensor, event_embedding: torch.Tensor,
                event_time: torch.Tensor, event_mask: torch.Tensor,
                boundary: torch.Tensor) -> torch.Tensor:
        local_state = self.local(event_embedding, event_time, event_mask, boundary)
        return global_state + torch.tanh(self.gate) * local_state


def install_eventflow_boundary_state(model: nn.Module) -> nn.Module:
    """Replace EventFlow's uniform mean with boundary-state aggregation."""
    device = next(model.parameters()).device
    model.boundary_state = BoundaryStateAggregation().to(device)

    def point_logits(this, x_cond, cond_mask, h):
        batch, width = x_cond.shape
        values = torch.cat([x_cond, h[:, None]], dim=-1)
        full_mask = torch.cat([cond_mask, torch.ones_like(h[:, None])], dim=-1)
        encoded = this.encoder.embed(
            values, full_mask, torch.zeros(batch, device=x_cond.device)
        )
        state = this.boundary_state(encoded[:, :width], x_cond, cond_mask, h)
        return this.fin(state)

    model.point_logits = MethodType(point_logits, model)
    return model


def install_eventflow_residual_boundary_state(model: nn.Module) -> nn.Module:
    """Keep upstream global pooling and add a zero-initialized local residual."""
    device = next(model.parameters()).device
    model.residual_boundary_state = ResidualBoundaryStateAggregation().to(device)

    def point_logits(this, x_cond, cond_mask, h):
        batch, width = x_cond.shape
        values = torch.cat([x_cond, h[:, None]], dim=-1)
        full_mask = torch.cat([cond_mask, torch.ones_like(h[:, None])], dim=-1)
        encoded = this.encoder.embed(
            values, full_mask, torch.zeros(batch, device=x_cond.device)
        )
        global_state = encoded.mean(dim=1)
        state = this.residual_boundary_state(
            global_state, encoded[:, :width], x_cond, cond_mask, h
        )
        return this.fin(state)

    model.point_logits = MethodType(point_logits, model)
    return model


class BoundaryActivityTilt(nn.Module):
    """Monotonically tilt count odds using boundary-local event activity."""

    def __init__(self, n_max: int, initial_decay: float = 1.0):
        super().__init__()
        inverse_softplus = torch.log(torch.expm1(torch.tensor(initial_decay)))
        self.log_decay = nn.Parameter(inverse_softplus)
        self.strength = nn.Parameter(torch.zeros(()))
        self.register_buffer("count_axis", torch.linspace(-1.0, 1.0, n_max + 1))

    def forward(self, logits: torch.Tensor, event_time: torch.Tensor,
                event_mask: torch.Tensor, boundary: torch.Tensor) -> torch.Tensor:
        lag = (boundary[:, None] - event_time).clamp_min(0)
        decay = F.softplus(self.log_decay)
        mass = (torch.exp(-decay * lag) * event_mask.to(logits.dtype)).sum(dim=1)
        activity = torch.log1p(mass)
        return logits + self.strength * activity[:, None] * self.count_axis[None, :]


class CenteredBoundaryActivityTilt(nn.Module):
    """A one-learned-scalar tilt centered on training-set activity."""

    def __init__(self, n_max: int, decay: float = 1.0):
        super().__init__()
        self.decay = float(decay)
        self.strength = nn.Parameter(torch.zeros(()))
        self.register_buffer("activity_center", torch.zeros(()))
        self.register_buffer("count_axis", torch.linspace(-1.0, 1.0, n_max + 1))

    def activity(self, event_time: torch.Tensor, event_mask: torch.Tensor,
                 boundary: torch.Tensor) -> torch.Tensor:
        lag = (boundary[:, None] - event_time).clamp_min(0)
        mass = (torch.exp(-self.decay * lag) * event_mask.to(event_time.dtype)).sum(1)
        return torch.log1p(mass)

    def forward(self, logits: torch.Tensor, event_time: torch.Tensor,
                event_mask: torch.Tensor, boundary: torch.Tensor) -> torch.Tensor:
        centered = self.activity(event_time, event_mask, boundary) - self.activity_center
        return logits + self.strength * centered[:, None] * self.count_axis[None, :]


def install_eventflow_boundary_activity_tilt(model: nn.Module) -> nn.Module:
    """Wrap the upstream logits with a one-strength conditional count tilt."""
    device = next(model.parameters()).device
    original_point_logits = model.point_logits
    model.boundary_activity_tilt = BoundaryActivityTilt(model.n_max).to(device)

    def point_logits(this, x_cond, cond_mask, h):
        logits = original_point_logits(x_cond, cond_mask, h)
        return this.boundary_activity_tilt(logits, x_cond, cond_mask, h)

    model.point_logits = MethodType(point_logits, model)
    return model


def install_eventflow_centered_activity_tilt(model: nn.Module) -> nn.Module:
    """Install fixed-decay, training-centered BAT on the upstream logits."""
    device = next(model.parameters()).device
    original_point_logits = model.point_logits
    model.centered_activity_tilt = CenteredBoundaryActivityTilt(model.n_max).to(device)

    def point_logits(this, x_cond, cond_mask, h):
        logits = original_point_logits(x_cond, cond_mask, h)
        return this.centered_activity_tilt(logits, x_cond, cond_mask, h)

    model.point_logits = MethodType(point_logits, model)
    return model


@torch.no_grad()
def fit_eventflow_activity_center(model: nn.Module, histories: list,
                                  boundaries, device: torch.device,
                                  batch_size: int = 512) -> None:
    """Fix centered BAT's activity origin using training histories only."""
    operator = getattr(model, "centered_activity_tilt", None)
    if operator is None:
        return
    total = torch.zeros((), device=device)
    number = 0
    scalar_boundary = isinstance(boundaries, (float, int))
    for start in range(0, len(histories), batch_size):
        chunk = histories[start:start + batch_size]
        width = max(map(len, chunk))
        values = torch.zeros(len(chunk), width, device=device)
        mask = torch.zeros(len(chunk), width, dtype=torch.bool, device=device)
        for row, history in enumerate(chunk):
            values[row, :len(history)] = torch.as_tensor(history, device=device)
            mask[row, :len(history)] = True
        if scalar_boundary:
            boundary = torch.full((len(chunk),), float(boundaries), device=device)
        else:
            boundary = torch.as_tensor(boundaries[start:start + len(chunk)], device=device)
        total += operator.activity(values, mask, boundary).sum()
        number += len(chunk)
    operator.activity_center.copy_(total / number)
