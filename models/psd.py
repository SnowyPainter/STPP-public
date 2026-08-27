"""Local Point Set Diffusion adapter with a native cardinality objective.
The upstream implementation remains unmodified in
``external/point-set-diffusion-official``. This module reads expected count
directly from PSD's retention probabilities and insertion intensity.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch


_ROOT = Path(__file__).resolve().parents[1]
_UPSTREAM = _ROOT / "external" / "point-set-diffusion-official"
if not (_UPSTREAM / "ps_diff" / "diffusion" / "model.py").exists():
    raise ImportError("bundled PSD backend is missing: external/point-set-diffusion-official")
if str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))


def psd_training_terms(model, clean_batch, cutoff: float | None = None):
    """Return PSD loss, native expected count, and observed count.

    With ``cutoff``, expected and observed counts are restricted to the future
    interval ``(cutoff, 1]`` in PSD's normalized coordinate system.
    """
    diffusion_step = model.get_n(
        min=0, max=model.steps, shape=(len(clean_batch),),
        device=clean_batch.points.device,
    )
    noisy, thinned = model.noise(x_0=clean_batch, n=diffusion_step)
    time_embedding, event_embedding = model.compute_emb(n=diffusion_step, x_n=noisy)
    retain_logits = model.classifier_model(
        dif_time_emb=time_embedding, event_emb=event_embedding,
    )
    log_likelihood = model.intensity_model.log_likelihood(
        event_emb=event_embedding, dif_time_emb=time_embedding,
        x_0=thinned, x_n=noisy,
    )

    valid = noisy.mask[:, :, 0]
    classification = torch.nn.functional.binary_cross_entropy_with_logits(
        retain_logits[valid], noisy.kept[valid].float(), reduction="sum"
    ) / len(clean_batch)
    base_loss = (classification - log_likelihood.mean()) / model.n_max

    density, cumulative_intensity = model.intensity_model.get_distribution(
        event_emb=event_embedding, dif_time_emb=time_embedding, x_n=noisy, L=1,
    )
    upper = torch.ones(len(clean_batch), 1, 1, device=clean_batch.points.device)
    upper_mass = density.cdf(upper).reshape(len(clean_batch))
    retain_probability = retain_logits.sigmoid()
    if cutoff is None:
        retained = (retain_probability * valid).sum(dim=1)
        inserted = cumulative_intensity * upper_mass
        target = clean_batch.unpadded_length
    else:
        future_noisy = valid & (noisy.points[:, :, 0] > cutoff)
        retained = (retain_probability * future_noisy).sum(dim=1)
        lower = torch.full_like(upper, cutoff)
        lower_mass = density.cdf(lower).reshape(len(clean_batch))
        inserted = cumulative_intensity * (upper_mass - lower_mass).clamp_min(0.0)
        target = ((clean_batch.points[:, :, 0] > cutoff) & clean_batch.mask[:, :, 0]).sum(dim=1)
    return base_loss, retained + inserted, target


def psd_per_example_loss(model, clean_batch) -> torch.Tensor:
    """Original PSD retention and intensity objective per sequence."""
    logits, log_likelihood, noisy = model(clean_batch)
    valid = noisy.mask[:, :, 0]
    event_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, noisy.kept.float(), reduction="none"
    ) * valid
    classification = event_loss.sum(dim=1)
    return (classification - log_likelihood) / model.n_max


def _poisson_binomial(probability: torch.Tensor, maximum: int) -> torch.Tensor:
    """Distribution of a masked collection of independent Bernoulli events."""
    batch = probability.shape[0]
    distribution = probability.new_zeros(batch, maximum + 1)
    distribution[:, 0] = 1.0
    for column in range(probability.shape[1]):
        chance = probability[:, column:column + 1]
        shifted = torch.nn.functional.pad(distribution[:, :-1], (1, 0))
        distribution = distribution * (1.0 - chance) + shifted * chance
    return distribution


def _poisson_distribution(rate: torch.Tensor, maximum: int) -> torch.Tensor:
    counts = torch.arange(maximum + 1, dtype=rate.dtype, device=rate.device)
    log_probability = (
        counts[None, :] * rate.clamp_min(1e-8).log()[:, None]
        - rate[:, None]
        - torch.lgamma(counts + 1)[None, :]
    )
    probability = log_probability.exp()
    # Put the truncated upper tail in the final count class.
    tail = probability[:, -1:] + (1.0 - probability.sum(dim=1, keepdim=True)).clamp_min(0.0)
    return torch.cat((probability[:, :-1], tail), dim=1)


def implied_count_logits(retain_probability: torch.Tensor, insertion_rate: torch.Tensor,
                         maximum: int) -> torch.Tensor:
    """Compose PSD's Bernoulli retention and Poisson insertion count laws."""
    retained = _poisson_binomial(retain_probability, maximum)
    inserted = _poisson_distribution(insertion_rate, maximum)
    fft_size = 2 * maximum + 1
    convolved = torch.fft.irfft(
        torch.fft.rfft(retained, n=fft_size) * torch.fft.rfft(inserted, n=fft_size),
        n=fft_size,
    )[:, :maximum + 1]
    tail = convolved[:, -1:] + (1.0 - convolved.sum(dim=1, keepdim=True)).clamp_min(0.0)
    convolved = torch.cat((convolved[:, :-1], tail), dim=1)
    return convolved.clamp_min(1e-12).log()


def psd_count_logits(model, clean_batch, cutoff: float | None = None):
    """Return base PSD loss and its native implied reconstruction-count logits."""
    diffusion_step = model.get_n(
        min=0, max=model.steps, shape=(len(clean_batch),),
        device=clean_batch.points.device,
    )
    noisy, thinned = model.noise(x_0=clean_batch, n=diffusion_step)
    time_embedding, event_embedding = model.compute_emb(n=diffusion_step, x_n=noisy)
    retain_logits = model.classifier_model(
        dif_time_emb=time_embedding, event_emb=event_embedding,
    )
    log_likelihood = model.intensity_model.log_likelihood(
        event_emb=event_embedding, dif_time_emb=time_embedding,
        x_0=thinned, x_n=noisy,
    )
    valid = noisy.mask[:, :, 0]
    classification = torch.nn.functional.binary_cross_entropy_with_logits(
        retain_logits[valid], noisy.kept[valid].float(), reduction="sum"
    ) / len(clean_batch)
    base_loss = (classification - log_likelihood.mean()) / model.n_max
    density, cumulative_intensity = model.intensity_model.get_distribution(
        event_emb=event_embedding, dif_time_emb=time_embedding, x_n=noisy, L=1,
    )
    upper = torch.ones(len(clean_batch), 1, 1, device=clean_batch.points.device)
    upper_mass = density.cdf(upper).reshape(len(clean_batch))
    if cutoff is None:
        probability = retain_logits.sigmoid() * valid
        insertion_rate = cumulative_intensity * upper_mass
        target = clean_batch.unpadded_length
    else:
        future_noisy = valid & (noisy.points[:, :, 0] > cutoff)
        probability = retain_logits.sigmoid() * future_noisy
        lower = torch.full_like(upper, cutoff)
        lower_mass = density.cdf(lower).reshape(len(clean_batch))
        insertion_rate = cumulative_intensity * (upper_mass - lower_mass).clamp_min(0.0)
        target = ((clean_batch.points[:, :, 0] > cutoff) & clean_batch.mask[:, :, 0]).sum(dim=1)
    return base_loss, implied_count_logits(probability, insertion_rate, model.n_max), target
