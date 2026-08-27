"""Known point processes used to measure conditional future-count laws."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProcessSpec:
    name: str
    rate: float = 20.0
    amplitude: float = 0.7
    period: float = 1.0
    alpha: float = 0.8
    beta: float = 2.0
    sc_mu: float = 1.0
    sc_alpha: float = 0.15
    renewal_shape: float = 1.5
    renewal_scale: float = 0.1


def _poisson(spec, start, end, rng):
    count = rng.poisson(spec.rate * (end - start))
    return np.sort(rng.uniform(start, end, count)).astype(np.float32)


def _inhomogeneous(spec, start, end, rng):
    upper = spec.rate * (1.0 + abs(spec.amplitude))
    count = rng.poisson(upper * (end - start))
    proposed = rng.uniform(start, end, count)
    intensity = spec.rate * (1.0 + spec.amplitude * np.sin(2.0 * np.pi * proposed / spec.period))
    return np.sort(proposed[rng.random(count) < intensity / upper]).astype(np.float32)


def _hawkes(spec, history, start, end, rng, max_events=10000):
    if not 0.0 <= spec.alpha / spec.beta < 1.0:
        raise ValueError("Hawkes branching ratio alpha/beta must be in [0, 1).")
    current = float(start)
    excitation = float(sum(spec.alpha * np.exp(-spec.beta * (current - t)) for t in np.asarray(history) if t < start))
    generated = []
    while current < end and len(generated) < max_events:
        upper = spec.rate + excitation
        delta = float(rng.exponential(1.0 / max(upper, 1e-12)))
        proposal = current + delta
        if proposal >= end:
            break
        excitation *= np.exp(-spec.beta * delta)
        current = proposal
        if rng.random() <= (spec.rate + excitation) / upper:
            generated.append(current)
            excitation += spec.alpha
    if len(generated) == max_events:
        raise RuntimeError("Hawkes simulation hit max_events; check stability.")
    return np.asarray(generated, dtype=np.float32)


def _self_correcting(spec, history, start, end, rng, max_events=10000):
    """Exact simulation for lambda(t|H_t)=exp(sc_mu*t-sc_alpha*N(t))."""
    if spec.sc_mu <= 0 or spec.sc_alpha <= 0:
        raise ValueError("Self-correcting parameters must be positive.")
    current = float(start)
    count = int(np.sum(np.asarray(history) < start))
    generated = []
    while current < end and len(generated) < max_events:
        exponential = float(rng.exponential())
        exp_proposal = np.exp(spec.sc_mu * current) + spec.sc_mu * exponential * np.exp(spec.sc_alpha * count)
        proposal = float(np.log(exp_proposal) / spec.sc_mu)
        if proposal >= end:
            break
        generated.append(proposal)
        current = proposal
        count += 1
    if len(generated) == max_events:
        raise RuntimeError("Self-correcting simulation hit max_events.")
    return np.asarray(generated, dtype=np.float32)


def _renewal(spec, history, start, end, rng, max_events=10000):
    """Weibull renewal simulation conditional on the age at ``start``."""
    shape, scale = spec.renewal_shape, spec.renewal_scale
    if shape <= 0 or scale <= 0:
        raise ValueError("Renewal shape and scale must be positive.")
    past = np.asarray(history)
    last = float(past[past < start].max()) if np.any(past < start) else 0.0
    age = max(float(start) - last, 0.0)
    # If W~Weibull(k,scale), then W^k/scale^k is Exp(1). Conditional
    # survival beyond age is therefore obtained by adding an exponential.
    total_wait = (age**shape + scale**shape * float(rng.exponential())) ** (1.0 / shape)
    current = last + total_wait
    generated = []
    while current < end and len(generated) < max_events:
        if current >= start:
            generated.append(current)
        current += scale * float(rng.weibull(shape))
    if len(generated) == max_events:
        raise RuntimeError("Renewal simulation hit max_events.")
    return np.asarray(generated, dtype=np.float32)


def simulate(spec, start, end, rng, history=None):
    history = np.empty(0, dtype=np.float32) if history is None else np.asarray(history, dtype=np.float32)
    if spec.name == "poisson": return _poisson(spec, start, end, rng)
    if spec.name == "inhomogeneous_poisson": return _inhomogeneous(spec, start, end, rng)
    if spec.name == "hawkes": return _hawkes(spec, history, start, end, rng)
    if spec.name == "self_correcting": return _self_correcting(spec, history, start, end, rng)
    if spec.name == "renewal": return _renewal(spec, history, start, end, rng)
    raise KeyError(spec.name)


def simulate_full(spec, horizon, rng):
    return simulate(spec, 0.0, horizon, rng)
