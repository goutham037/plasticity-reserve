"""Plasticity measurements.

All quantities are computed from a *probe batch* of hidden activations,
H of shape (n_samples, n_units), captured per hidden layer. The central
object is the Plasticity Reserve Index (PRI), a single scalar in [0, 1]
that combines how many directions a layer actually uses (effective rank)
with how many of its units are still functionally alive (activity).

The design goal is cheapness: everything here is an O(n_units^2 * n_samples)
SVD on a small probe batch, computed only every `eval_every` steps, so the
signal is essentially free relative to training.
"""
from __future__ import annotations

import torch


def effective_rank(H: torch.Tensor, eps: float = 1e-12) -> float:
    """Roy & Vetterli (2007) effective rank of an activation matrix.

    erank = exp(H_entropy of the normalised singular-value spectrum).
    Returns a value in [1, min(n, d)]. A full-rank, isotropic
    representation approaches d; a collapsed one approaches 1.
    """
    if H.ndim != 2:
        raise ValueError(f"expected (n, d) matrix, got shape {tuple(H.shape)}")
    # Work in float64 for a stable spectrum on tiny probe batches.
    s = torch.linalg.svdvals(H.double())
    total = s.sum()
    if total <= eps:
        return 1.0
    p = s / total
    entropy = -(p * (p + eps).log()).sum()
    return float(torch.exp(entropy).item())


def normalized_effective_rank(H: torch.Tensor) -> float:
    """effective_rank / n_units, in (0, 1]."""
    d = H.shape[1]
    if d == 0:
        return 0.0
    return effective_rank(H) / d


def active_fraction(H: torch.Tensor, tau: float = 1e-3) -> float:
    """Fraction of units whose activation *varies* across the probe batch.

    A unit's activity is the standard deviation of its activation over the
    batch. This single criterion flags BOTH failure modes that destroy
    plasticity:
      * dead units  (ReLU stuck at 0)            -> std == 0
      * saturated units (stuck at a constant)    -> std ~= 0
    A unit is "active" iff its std exceeds `tau`.
    """
    if H.shape[1] == 0:
        return 0.0
    std = H.std(dim=0)
    return float((std > tau).float().mean().item())


def unit_activity(H: torch.Tensor) -> torch.Tensor:
    """Per-unit activity (std across the probe batch), shape (n_units,)."""
    return H.std(dim=0)


def plasticity_reserve(H: torch.Tensor, tau: float = 1e-3) -> float:
    """PRI for one layer: normalized effective rank * active fraction.

    Both factors live in [0, 1], so PRI in [0, 1]. It is high when the layer
    uses many independent directions AND keeps most of its units responsive,
    and it decays as either collapses. We multiply (rather than average) so
    that the collapse of *either* factor pulls the index down -- a layer that
    is full-rank but half-dead, or fully-alive but rank-1, has little usable
    plasticity left.
    """
    return normalized_effective_rank(H) * active_fraction(H, tau=tau)


def weight_magnitude(params) -> float:
    """Mean L2 norm per parameter tensor -- tracks the 'weights blow up'
    pathology reported in the plasticity literature."""
    with torch.no_grad():
        vals = [p.norm().item() / (p.numel() ** 0.5) for p in params if p.requires_grad]
    return sum(vals) / max(len(vals), 1)
