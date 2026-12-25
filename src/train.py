"""Online training loop on the Slowly-Changing Regression stream, with
plasticity logging and a pluggable intervention controller.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Dict

import torch

from .data import ContinualRegressionTasks
from .models import ProbeMLP
from .metrics import (
    plasticity_reserve, normalized_effective_rank, active_fraction,
    weight_magnitude,
)
from .interventions import build


@dataclass
class Config:
    steps: int = 120_000
    batch_size: int = 32
    lr: float = 0.06
    hidden: List[int] = field(default_factory=lambda: [16])
    m: int = 20
    n_teacher: int = 20
    task_len: int = 400
    control_every: int = 200
    log_every: int = 400
    probe_n: int = 512
    tau: float = 1e-3
    intervention: str = "sgd"
    pri_kwargs: dict = field(default_factory=dict)   # overrides for PRIController
    seed: int = 0
    device: str = "cpu"


def run_experiment(cfg: Config) -> Dict:
    torch.manual_seed(cfg.seed)
    stream = ContinualRegressionTasks(
        m=cfg.m, n_teacher=cfg.n_teacher, task_len=cfg.task_len,
        seed=cfg.seed, device=cfg.device,
    )
    model = ProbeMLP(in_dim=cfg.m, hidden=cfg.hidden, out_dim=1).to(cfg.device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
    ctrl = build(cfg.intervention, model, **cfg.pri_kwargs)
    loss_fn = torch.nn.MSELoss()

    log = {
        "step": [], "online_mse": [], "pri": [], "erank": [],
        "active_frac": [], "weight_mag": [], "cum_resets": [],
        "task_id": [], "task_mse": [], "task_pri": [],
    }
    window_sq, window_n = 0.0, 0
    task_sq, task_n, cur_task = 0.0, 0, stream.task_id
    cum_resets = 0

    probe = stream.probe_batch(cfg.probe_n)

    for step in range(1, cfg.steps + 1):
        x, y = stream.batch(cfg.batch_size)
        if stream.task_id != cur_task:            # task boundary -> flush
            with torch.no_grad():
                model(probe)
                pri_now = [plasticity_reserve(H, tau=cfg.tau) for H in model.activations]
            log["task_id"].append(cur_task)
            log["task_mse"].append(task_sq / max(task_n, 1))
            log["task_pri"].append(sum(pri_now) / len(pri_now))
            task_sq, task_n, cur_task = 0.0, 0, stream.task_id
        pred = model(x)
        loss = loss_fn(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        lv = float(loss.item())
        window_sq += lv
        window_n += 1
        task_sq += lv
        task_n += 1

        # --- control tick: measure plasticity, maybe intervene ---
        if step % cfg.control_every == 0:
            with torch.no_grad():
                model(probe)                      # populate activations
                acts = model.activations
                pri = [plasticity_reserve(H, tau=cfg.tau) for H in acts]
            cum_resets += ctrl.tick(model, opt, step, acts, pri)

        # --- logging ---
        if step % cfg.log_every == 0:
            with torch.no_grad():
                model(probe)
                acts = model.activations
                pri = [plasticity_reserve(H, tau=cfg.tau) for H in acts]
                er = [normalized_effective_rank(H) for H in acts]
                af = [active_fraction(H, tau=cfg.tau) for H in acts]
            log["step"].append(step)
            log["online_mse"].append(window_sq / max(window_n, 1))
            log["pri"].append(sum(pri) / len(pri))
            log["erank"].append(sum(er) / len(er))
            log["active_frac"].append(sum(af) / len(af))
            log["weight_mag"].append(weight_magnitude(model.parameters()))
            log["cum_resets"].append(cum_resets)
            window_sq, window_n = 0.0, 0

    if task_n > 0:                                # flush final task
        with torch.no_grad():
            model(probe)
            pri_now = [plasticity_reserve(H, tau=cfg.tau) for H in model.activations]
        log["task_id"].append(cur_task)
        log["task_mse"].append(task_sq / task_n)
        log["task_pri"].append(sum(pri_now) / len(pri_now))

    result = {"config": asdict(cfg), "log": log}
    if hasattr(ctrl, "triggers"):
        result["triggers"] = ctrl.triggers
    return result
