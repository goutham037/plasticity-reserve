"""Plasticity remedies, as interchangeable controllers.

Every controller is invoked once per *control tick* (every `control_every`
training steps) and may reinitialise hidden units. Keeping the invocation
cadence identical across methods is what makes the comparison fair: the only
thing that differs is *which* units get reset and *when*.

Controllers implemented
------------------------
NoIntervention   : plain SGD baseline (shows plasticity loss).
ContinualBackprop: resets the lowest-utility mature units EVERY tick
                   (blind + periodic) -- Dohare/Mahmood style.
ShrinkPerturb    : w <- shrink*w + perturb*noise for all params, EVERY tick
                   -- Ash & Adams (NeurIPS 2020) style.
PRIController     : OUR method. Resets the lowest-utility units ONLY when the
                   Plasticity Reserve Index triggers an early warning
                   (level below theta OR falling faster than delta). Targeted
                   (which units) + triggered (when) instead of blind+periodic.

`utility` of a hidden unit = activity (std over the probe batch) * L2 norm of
its outgoing weights -- the contribution measure from continual backprop.
Low-utility units are the ones safe and worthwhile to replace.
"""
from __future__ import annotations

from typing import List

import torch

from .metrics import (
    unit_activity, plasticity_reserve, normalized_effective_rank,
    active_fraction,
)


def _utilities(model, acts: List[torch.Tensor]) -> List[torch.Tensor]:
    us = []
    for li, H in enumerate(acts):
        us.append(unit_activity(H) * model.outgoing_norm(li))
    return us


class NoIntervention:
    name = "sgd"

    def tick(self, model, optimizer, step, acts, pri):
        return 0


class ContinualBackprop:
    name = "cbp"

    def __init__(self, model, rho: float = 0.05, maturity_ticks: int = 5):
        self.rho = rho
        self.maturity = maturity_ticks
        self.age = [torch.zeros(h, dtype=torch.long) for h in model.hidden_sizes]

    def tick(self, model, optimizer, step, acts, pri):
        n_reset = 0
        us = _utilities(model, acts)
        for li, u in enumerate(us):
            self.age[li] += 1
            k = max(1, int(self.rho * u.numel()))
            mature = (self.age[li] >= self.maturity).nonzero(as_tuple=True)[0]
            if mature.numel() == 0:
                continue
            order = torch.argsort(u[mature])          # lowest utility first
            picked = mature[order[:k]]
            n_reset += model.reinit_units(li, picked, optimizer)
            self.age[li][picked] = 0
        return n_reset


class ShrinkPerturb:
    name = "shrink_perturb"

    def __init__(self, shrink: float = 0.8, perturb: float = 0.01):
        self.shrink = shrink
        self.perturb = perturb

    @torch.no_grad()
    def tick(self, model, optimizer, step, acts, pri):
        for p in model.parameters():
            if p.requires_grad:
                p.mul_(self.shrink).add_(self.perturb * torch.randn_like(p))
        return 0  # not a per-unit reset; budget accounted separately


class PRIController:
    """Our early-warning controller (self-calibrating).

    The absolute value of a healthy PRI depends on width and task, so a fixed
    level threshold is meaningless across settings. Instead the controller
    *learns* each layer's healthy baseline P_ref as the EMA of PRI over a short
    warm-up, then fires when PRI has dropped to a fraction `kappa` of that
    baseline (a relative level drop) OR is falling faster than `delta` per tick
    (the predictive slope term). On firing it reinitialises the `rho`
    lowest-utility units and enters a refractory period, so a single dip cannot
    cause repeated churn. Because it fires only on triggered ticks, its reset
    budget is at most that of blind-periodic continual backprop, usually far
    less -- the empirical question is whether error stays as low.
    """
    name = "pri"

    def __init__(self, model, rho: float = 0.05, kappa: float = 0.7,
                 delta: float = 0.01, ema: float = 0.3,
                 warmup: int = 5, refractory: int = 3,
                 signal: str = "pri", targeted: bool = True, tau: float = 1e-3):
        # ablation knobs:
        #   signal   : 'pri' (product), 'erank', or 'active' -- which scalar triggers
        #   targeted : True picks lowest-utility units; False picks at random
        #   kappa=0  : disables the level term (slope-only)
        #   delta=inf: disables the slope term (level-only)
        self.rho = rho
        self.kappa = kappa
        self.delta = delta
        self.beta = ema
        self.warmup = warmup
        self.refractory = refractory
        self.signal = signal
        self.targeted = targeted
        self.tau = tau
        n = len(model.hidden_sizes)
        self.ema_pri: List[float | None] = [None] * n
        self.prev_ema: List[float | None] = [None] * n
        self.p_ref: List[float | None] = [None] * n
        self.seen = 0
        self.cooldown = [0] * n
        self.triggers = 0

    def _signal(self, acts):
        if self.signal == "erank":
            return [normalized_effective_rank(H) for H in acts]
        if self.signal == "active":
            return [active_fraction(H, tau=self.tau) for H in acts]
        return [plasticity_reserve(H, tau=self.tau) for H in acts]  # 'pri'

    def tick(self, model, optimizer, step, acts, pri):
        self.seen += 1
        n_reset = 0
        us = _utilities(model, acts)
        sig = self._signal(acts) if self.signal != "pri" else pri
        for li in range(len(sig)):
            cur = sig[li]
            if self.ema_pri[li] is None:
                self.ema_pri[li] = cur
                self.prev_ema[li] = cur
                self.p_ref[li] = cur
                continue
            self.prev_ema[li] = self.ema_pri[li]
            self.ema_pri[li] = (1 - self.beta) * self.ema_pri[li] + self.beta * cur
            slope = self.ema_pri[li] - self.prev_ema[li]

            # calibrate the healthy baseline during warm-up (take the max EMA
            # seen, so a baseline is not set during an early transient dip)
            if self.seen <= self.warmup:
                self.p_ref[li] = max(self.p_ref[li], self.ema_pri[li])
                continue

            if self.cooldown[li] > 0:
                self.cooldown[li] -= 1
                continue

            level_drop = self.ema_pri[li] < self.kappa * self.p_ref[li]
            fast_fall = slope < -self.delta
            if level_drop or fast_fall:
                u = us[li]
                k = max(1, int(self.rho * u.numel()))
                if self.targeted:
                    picked = torch.argsort(u)[:k]            # lowest utility
                else:
                    picked = torch.randperm(u.numel())[:k]   # random (ablation)
                n_reset += model.reinit_units(li, picked, optimizer)
                self.cooldown[li] = self.refractory
                self.triggers += 1
        return n_reset


def build(name: str, model, **kwargs):
    name = name.lower()
    if name in ("sgd", "none", "baseline"):
        return NoIntervention()
    if name == "cbp":
        return ContinualBackprop(model, **kwargs)
    if name in ("shrink_perturb", "sp"):
        return ShrinkPerturb(**kwargs)
    if name == "pri":
        return PRIController(model, **kwargs)
    raise ValueError(f"unknown intervention: {name}")
