"""Local adapter for the bundled EventFlow count model.

The upstream EventFlow implementation is MIT licensed and kept unmodified in
``external/eventflow-official``. This module is the stable local API used by
our experiments; no experiment should import upstream modules directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn


_ROOT = Path(__file__).resolve().parents[1]
_UPSTREAM = _ROOT / "external" / "eventflow-official"
if not (_UPSTREAM / "nn" / "transformer.py").exists():
    raise ImportError("bundled EventFlow backend is missing: external/eventflow-official")
if str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))

from nn.transformer import make_model as _make_upstream_model  # noqa: E402


def build_eventflow_count_model(*, layers: int, d_model: int, d_ff: int,
                                heads: int, dropout: float, n_max: int) -> nn.Module:
    """Build the original EventFlow count head through a local, pinned API."""
    _, classifier = _make_upstream_model(N=layers, d_model=d_model, d_ff=d_ff,
                                         h=heads, dropout=dropout, n_max=n_max)
    return classifier


def pad_event_histories(histories: list, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(map(len, histories))
    values = torch.zeros(len(histories), width, device=device)
    mask = torch.zeros(len(histories), width, dtype=torch.bool, device=device)
    for row, history in enumerate(histories):
        values[row, :len(history)] = torch.as_tensor(history, device=device)
        mask[row, :len(history)] = True
    return values, mask


def eventflow_count_logits(model: nn.Module, histories: list, cutoff: float,
                           device: torch.device) -> torch.Tensor:
    values, mask = pad_event_histories(histories, device)
    normalized = values * 2 - 1
    horizon = torch.full((len(histories),), cutoff * 2 - 1, device=device)
    return model.point_logits(normalized * mask, mask, horizon)


def eventflow_per_example_loss(model: nn.Module, histories: list, targets: torch.Tensor,
                               cutoff: float, device: torch.device) -> torch.Tensor:
    """Original EventFlow count objective before reduction over histories."""
    values, mask = pad_event_histories(histories, device)
    values = values * 2 - 1
    horizon = torch.full((len(histories),), cutoff * 2 - 1, device=device)
    logits = model.point_logits(values * mask, mask, horizon)
    one_hot = torch.nn.functional.one_hot(targets, model.n_max + 1).to(logits.dtype)
    classification = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, one_hot, reduction="none"
    ).mean(dim=1)
    counts = torch.arange(logits.shape[1], device=device)
    transport = ((targets[:, None] - counts[None, :]).square()
                 * torch.softmax(logits, dim=1)).mean(dim=1)
    return classification + (model.alpha / model.n_max ** 2) * transport
