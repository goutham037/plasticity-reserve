"""Continual Regression Tasks -- a sequence-of-tasks plasticity testbed in
the style of Dohare et al. (Nature 2024) and the broader loss-of-plasticity
literature (Lyle et al. 2023; Abbas et al. 2023).

Why a task sequence: the single most robust way to *reliably* elicit loss of
plasticity on a laptop-CPU budget is to make the network learn a stream of
fresh targets. Every `task_len` steps a brand-new random teacher is sampled.
A healthy learner fits each new task about as well as the first; a network
that has lost plasticity fits *later* tasks progressively worse -- even
though every task is individually just as learnable. That upward drift of
per-task error is the phenomenon under study.

Construction of one task
------------------------
* Inputs x in {0,1}^m, last bit a constant 1 (bias input).
* Teacher = single hidden layer of `n_teacher` Linear Threshold Units:
      s_j = 1[w_j . x > theta_j],  y = sum_j v_j * s_j
  with w_j in {-1,+1}, v_j in {-1,+1}, and thresholds theta_j calibrated so
  each LTU fires on ~50% of inputs (a hard but learnable target).
The input distribution is fixed; only the target function changes per task,
which isolates plasticity from input drift.
"""
from __future__ import annotations

import torch


class ContinualRegressionTasks:
    def __init__(self, m: int = 20, n_teacher: int = 100,
                 task_len: int = 2_000, seed: int = 0, device: str = "cpu"):
        self.m = m
        self.n_teacher = n_teacher
        self.task_len = task_len
        self.device = device
        self.g = torch.Generator(device="cpu").manual_seed(seed)
        self._step = 0
        self.task_id = -1
        self._new_task()

    def _new_task(self) -> None:
        self.task_id += 1
        g, m, n = self.g, self.m, self.n_teacher
        W = (torch.randint(0, 2, (n, m), generator=g).float() * 2 - 1)
        self.teacher_W = W.to(self.device)
        self.teacher_v = ((torch.randint(0, 2, (n,), generator=g).float() * 2 - 1)).to(self.device)
        probe = (torch.randint(0, 2, (4096, m), generator=g).float()).to(self.device)
        probe[:, -1] = 1.0
        pre = probe @ self.teacher_W.t()
        self.teacher_theta = pre.median(dim=0).values

    def _teacher(self, x: torch.Tensor) -> torch.Tensor:
        pre = x @ self.teacher_W.t()
        s = (pre > self.teacher_theta).float()
        return s @ self.teacher_v

    def batch(self, batch_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
        if self._step > 0 and self._step % self.task_len == 0:
            self._new_task()
        x = (torch.randint(0, 2, (batch_size, self.m), generator=self.g).float()).to(self.device)
        x[:, -1] = 1.0
        y = self._teacher(x).unsqueeze(1)
        self._step += 1
        return x, y

    def probe_batch(self, n: int = 512) -> torch.Tensor:
        x = (torch.randint(0, 2, (n, self.m), generator=self.g).float()).to(self.device)
        x[:, -1] = 1.0
        return x


# backwards-compatible alias
SlowlyChangingRegression = ContinualRegressionTasks
